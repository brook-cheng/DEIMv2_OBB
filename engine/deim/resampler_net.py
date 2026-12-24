"""Learning-to-Downsample style density-driven input resampler (direction 1, scheme 2).

This module implements the LtD-style non-uniform sampler for DEIMv2-OBB:

    x [B,3,T_data,T_data]
      -> DensityNet  -> d [B,1,256,256] (spatial softmax, sum=1 per sample)
      -> Eq.3        -> grid [B,2,T_model,T_model] (target -> source normalized coords)
      -> grid_sample -> x_warped [B,3,T_model,T_model]

Training additionally warps OBB targets into the sampled/mod space with a
fixed-point inverse map and builds a box-geometry density target d_t (rotated
Gaussian center, boundary raster prior, or their mixture).  Evaluation maps
predicted boxes back to the input space with the forward grid.

All geometry is performed in normalized square coordinates (N_aug / N_mod),
so no pixel-space OBB refit is needed.  The original LtD dense-segmentation
``grid_y`` / ``grid_inv`` (pixel scatter + hole filling) are intentionally not
used here: OBB boxes use continuous fixed-point mapping + proper_rect_fit.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core import register
from .obb_geometry import proper_rect_fit, xywhr_to_xyxyxyxy


def _to_hw(size) -> tuple[int, int]:
    if isinstance(size, (tuple, list)):
        if len(size) != 2:
            raise ValueError(f"size must be int or [H, W], got {size!r}")
        h, w = int(size[0]), int(size[1])
    elif isinstance(size, (int, float)):
        h = w = int(size)
    else:
        raise TypeError(f"unsupported size type: {type(size)}")
    if h <= 0 or w <= 0:
        raise ValueError(f"size must be positive, got {(h, w)}")
    return h, w


class DensityNet(nn.Module):
    """Small 3-conv density predictor from the LtD paper (Appendix A.7).

    Paper: three Conv3x3 + BN + ReLU with channels 3->24->24->3, a final
    Conv1x1 3->1, then spatial softmax.  Here BN is SyncBN for multi-GPU
    training, and the last 1x1 is zero-initialized so the initial density is
    uniform and the initial sampling grid is (approximately) identity.
    """

    def __init__(self, density_size=(256, 256), filters: int = 24):
        super().__init__()
        self.density_size = _to_hw(density_size)
        self.filters = int(filters)

        self.stem = nn.Sequential(
            nn.Conv2d(3, self.filters, kernel_size=3, padding=1, bias=False),
            nn.SyncBatchNorm(self.filters),
            nn.ReLU(inplace=False),
            nn.Conv2d(self.filters, self.filters, kernel_size=3, padding=1, bias=False),
            nn.SyncBatchNorm(self.filters),
            nn.ReLU(inplace=False),
            nn.Conv2d(self.filters, 3, kernel_size=3, padding=1, bias=False),
            nn.SyncBatchNorm(3),
            nn.ReLU(inplace=False),
        )
        self.out_conv = nn.Conv2d(3, 1, kernel_size=1)
        for m in self.stem.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(
                    m.weight, mode="fan_out", nonlinearity="relu"
                )
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = self.density_size
        x_lr = F.interpolate(
            x, size=(h, w), mode="bilinear", align_corners=False
        )
        logits = self.out_conv(self.stem(x_lr))
        # spatial softmax over H_d * W_d: every sample's density sums to 1.
        d = F.softmax(logits.reshape(logits.shape[0], 1, -1), dim=-1)
        return d.reshape(logits.shape[0], 1, h, w)


@register()
class ResamplerNet(nn.Module):
    """Density-driven non-uniform resampler for LtD-OBB (scheme 2).

    Parameters
    ----------
    out_size:
        Output sampling-grid size [H, W] (or int).  ``None`` means keep the
        input image size (current T_data == T_model == 1024).
    density_size:
        Resolution of the density grid (default 256x256).
    filters:
        Channel width of the three 3x3 convolutions in :class:`DensityNet`.
    sigma_k:
        Standard deviation (in density-grid cells) of the *fixed* Gaussian
        kernel in Eq.3.  NOT the FWHM used by the reference notebook/code.
    prior:
        Box-geometry density prior mode: ``gaussian``/``center``,
        ``boundary``, or ``mixed``.
    prior_beta:
        Mixing coefficient beta for ``prior='mixed'`` (center weight 1-beta).
    prior_raster_size:
        Raster size (pixels per side) used to rasterize each OBB for the
        boundary prior; average-pooled to ``density_size``.
    boundary_blur_sigma:
        Gaussian blur sigma for the boundary prior, in ``density_size`` cells.
    box_iters:
        Number of fixed-point iterations for ``boxes_to_warped``.
    """

    is_input_deformer = True
    PRIOR_ALIASES = {
        "gaussian": "gaussian",
        "center": "gaussian",
        "boundary": "boundary",
        "mixed": "mixed",
    }

    def __init__(
        self,
        out_size=None,
        density_size=(256, 256),
        filters: int = 24,
        sigma_k: float = 16.0,
        prior: str = "gaussian",
        prior_beta: float = 0.5,
        prior_raster_size: int = 512,
        boundary_blur_sigma: float = 1.0,
        box_iters: int = 10,
    ):
        super().__init__()
        self.out_size = None if out_size is None else _to_hw(out_size)
        self.density_size = _to_hw(density_size)
        self.filters = int(filters)
        self.sigma_k = float(sigma_k)
        if self.sigma_k <= 0:
            raise ValueError(f"sigma_k must be positive, got {sigma_k!r}")
        prior = str(prior).lower()
        if prior not in self.PRIOR_ALIASES:
            raise ValueError(
                f"unsupported prior={prior!r}; choose from {sorted(self.PRIOR_ALIASES)}"
            )
        self.prior = self.PRIOR_ALIASES[prior]
        self.prior_beta = float(prior_beta)
        self.prior_raster_size = int(prior_raster_size)
        self.boundary_blur_sigma = float(boundary_blur_sigma)
        self.box_iters = int(box_iters)
        if self.prior_raster_size <= 0:
            raise ValueError("prior_raster_size must be positive")
        if not (0.0 <= self.prior_beta <= 1.0):
            raise ValueError(f"prior_beta must be in [0,1], got {prior_beta!r}")
        if self.box_iters <= 0:
            raise ValueError("box_iters must be positive")

        self.density_net = DensityNet(
            density_size=self.density_size, filters=self.filters
        )

    # ------------------------------------------------------------------
    # Eq.3 grid construction
    # ------------------------------------------------------------------
    def _gaussian_kernel_1d(self, device, dtype=torch.float32):
        sigma = self.sigma_k
        radius = int(math.ceil(3.0 * sigma))
        coords = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
        kernel = torch.exp(-0.5 * (coords / sigma) ** 2)
        kernel = kernel / kernel.sum()
        return kernel, radius

    @staticmethod
    def _sep_conv_2d(values: torch.Tensor, kernel_1d: torch.Tensor) -> torch.Tensor:
        """Separable convolution on ``values`` with no padding (valid mode).

        Input ``[B,C,H+2r,W+2r]`` (already padded), output ``[B,C,H,W]``.
        The 2-D Gaussian kernel is separable, so this is exactly the same as
        convolving with the 97x97 isotropic Gaussian kernel, but much cheaper.
        """
        c = values.shape[1]
        k = kernel_1d.numel()
        kw = kernel_1d.view(1, 1, 1, k).expand(c, 1, 1, k).contiguous()
        kh = kernel_1d.view(1, 1, k, 1).expand(c, 1, k, 1).contiguous()
        out = F.conv2d(values, kw, groups=c)
        out = F.conv2d(out, kh, groups=c)
        return out

    def build_sampling_grid(
        self,
        d: torch.Tensor,
        output_size: Optional[Sequence[int]] = None,
    ) -> torch.Tensor:
        """Compute Eq.3 sampling grid from a density map.

        Parameters
        ----------
        d: [B,1,Dh,Dw]
            Spatial-softmax density map.
        output_size: [H_out, W_out] or int
            Target grid size; default = density grid size.

        Returns
        -------
        grid: [B,2,H_out,W_out] float32
            Channel 0/1 are (x, y) source coordinates in ``[-1, 1]``
            (target/sampling output space -> input normalized coordinates),
            suitable for ``F.grid_sample(..., align_corners=False)`` after
            ``grid.permute(0, 2, 3, 1)``.
        """
        if d.ndim != 4 or d.shape[1] != 1:
            raise ValueError(f"density must be [B,1,Dh,Dw], got {tuple(d.shape)}")
        dh, dw = int(d.shape[-2]), int(d.shape[-1])
        device = d.device
        # Keep the coordinate arithmetic in fp32 and disable autocast so a
        # bf16 training autocast context cannot reduce sub-pixel accuracy.
        # Gradients still flow back through d.float().
        amp_device = device.type if device.type in ("cuda", "cpu") else "cpu"
        with torch.autocast(device_type=amp_device, enabled=False):
            d32 = d.float()
            kernel, pad = self._gaussian_kernel_1d(device, dtype=torch.float32)

            d_pad = F.pad(d32, (pad, pad, pad, pad), mode="replicate")
            hpad = dh + 2 * pad
            wpad = dw + 2 * pad

            # Pixel-centre coordinates in [0,1], linearly extrapolated into
            # the padding region (not clamped).  With align_corners=False and
            # a uniform density, the weighted average at output cell (i,j)
            # equals the padded coordinate at its centre (i+0.5)/D.
            x_coord = (
                torch.arange(wpad, device=device, dtype=torch.float32) - pad + 0.5
            ) / float(dw)
            y_coord = (
                torch.arange(hpad, device=device, dtype=torch.float32) - pad + 0.5
            ) / float(dh)
            x_coord = x_coord.view(1, 1, 1, wpad)
            y_coord = y_coord.view(1, 1, hpad, 1)

            denom = self._sep_conv_2d(d_pad, kernel).clamp_min(1e-12)
            num_x = self._sep_conv_2d(d_pad * x_coord, kernel)
            num_y = self._sep_conv_2d(d_pad * y_coord, kernel)
            u = num_x / denom
            v = num_y / denom
            grid_low = torch.cat((u * 2.0 - 1.0, v * 2.0 - 1.0), dim=1)
            grid_low = grid_low.clamp(-1.0, 1.0)

        target = self.out_size if output_size is None else _to_hw(output_size)
        if target != (dh, dw):
            grid = F.interpolate(
                grid_low, size=target, mode="bilinear", align_corners=False
            )
        else:
            grid = grid_low
        return grid

    # ------------------------------------------------------------------
    # Box geometry in normalized N_aug / N_mod spaces
    # ------------------------------------------------------------------
    @staticmethod
    def _grid_to_norm_field(grid: torch.Tensor) -> torch.Tensor:
        if grid.ndim == 4 and grid.shape[0] == 1:
            grid = grid[0]
        if grid.ndim != 3 or grid.shape[0] != 2:
            raise ValueError(f"grid must be [2,H,W], got {tuple(grid.shape)}")
        return (grid.unsqueeze(0) + 1.0) * 0.5  # [1,2,H,W]

    @staticmethod
    def _sample_norm_field(s_norm: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
        """Evaluate normalized source coords field at normalized target points.

        s_norm: [1,2,H,W] values in [0,1] (source normalized coords).
        points: [K,2] values in [0,1] (target normalized coords).
        returns: [K,2] source normalized coords in [0,1].
        """
        q = (points.unsqueeze(0).unsqueeze(0) * 2.0 - 1.0).to(
            dtype=s_norm.dtype
        )  # [1,1,K,2]
        sampled = F.grid_sample(
            s_norm,
            q,
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )  # [1,2,1,K]
        return sampled[0, :, 0, :].transpose(0, 1)  # [K,2]

    @classmethod
    def _sample_grid_norm(cls, grid: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
        return cls._sample_norm_field(cls._grid_to_norm_field(grid), points)

    def _prep_boxes(self, boxes: torch.Tensor, grid: torch.Tensor):
        grid_d = grid.detach()
        boxes_f = boxes.to(device=grid.device, dtype=grid.dtype)
        return boxes_f, grid_d

    def boxes_to_warped(
        self, boxes: torch.Tensor, grid: torch.Tensor
    ) -> torch.Tensor:
        """Map GT OBB boxes from N_aug (input) to N_mod (sampled output).

        Solves S(q) = p by fixed-point iteration q <- q + p - S(q), where
        S: N_mod -> N_aug is the sampling grid and p are N_aug box corners.
        The returned boxes live in the sampled-output space N_mod; the grid
        is detached (targets are constants, not differentiated through S).
        """
        if boxes.numel() == 0:
            return boxes.reshape(0, 5).clone()
        boxes_f, grid_d = self._prep_boxes(boxes, grid)
        p = xywhr_to_xyxyxyxy(boxes_f)  # [N,4,2] in N_aug normalized coords
        q = p.clone()
        s_norm = self._grid_to_norm_field(grid_d)
        for _ in range(self.box_iters):
            q_flat = q.reshape(-1, 2)
            mapped = self._sample_norm_field(s_norm, q_flat).reshape_as(q)
            q = q + (p - mapped)
        out = proper_rect_fit(q)
        return out.to(dtype=boxes.dtype, device=boxes.device)

    def boxes_to_input(
        self, boxes: torch.Tensor, grid: torch.Tensor
    ) -> torch.Tensor:
        """Map predicted OBB boxes from N_mod (sampled) back to N_aug (input).

        Uses the forward mapping directly: corners q -> S(q), then
        ``proper_rect_fit`` in the input normalized space.  Used during
        validation/inference so downstream evaluation sees N_aug boxes.
        """
        if boxes.numel() == 0:
            return boxes.reshape(0, 5).clone()
        boxes_f, grid_d = self._prep_boxes(boxes, grid)
        q = xywhr_to_xyxyxyxy(boxes_f)
        s_norm = self._grid_to_norm_field(grid_d)
        mapped = self._sample_norm_field(s_norm, q.reshape(-1, 2)).reshape_as(q)
        out = proper_rect_fit(mapped)
        return out.to(dtype=boxes.dtype, device=boxes.device)

    # ------------------------------------------------------------------
    # Box-geometry density priors d_t
    # ------------------------------------------------------------------
    def _center_density_single(
        self, boxes: torch.Tensor, dh: int, dw: int
    ) -> torch.Tensor:
        """Candidate 1: per-box rotated Gaussian, per-box normalized, averaged."""
        device = boxes.device
        boxes = boxes.float()
        if boxes.numel() == 0:
            return torch.zeros((1, dh, dw), dtype=torch.float32, device=device)

        xs = torch.arange(dw, device=device, dtype=torch.float32) + 0.5
        ys = torch.arange(dh, device=device, dtype=torch.float32) + 0.5
        cx = boxes[:, 0] * float(dw)
        cy = boxes[:, 1] * float(dh)
        w = boxes[:, 2] * float(dw)
        h = boxes[:, 3] * float(dh)
        theta = boxes[:, 4]
        # sigma = half side in density-grid cells, lower-bounded by 0.5.
        sigma_w = torch.clamp(w / 2.0, min=0.5)
        sigma_h = torch.clamp(h / 2.0, min=0.5)

        out = torch.zeros((dh, dw), device=device, dtype=torch.float32)
        chunk = 32
        for start in range(0, boxes.shape[0], chunk):
            end = min(start + chunk, boxes.shape[0])
            c = cx[start:end].view(-1, 1, 1)
            c_y = cy[start:end].view(-1, 1, 1)
            sw = sigma_w[start:end].view(-1, 1, 1)
            sh = sigma_h[start:end].view(-1, 1, 1)
            th = theta[start:end].view(-1, 1, 1)
            cos_t, sin_t = torch.cos(th), torch.sin(th)
            dx = xs.view(1, 1, dw) - c  # [n,1,dw]
            dy = ys.view(1, dh, 1) - c_y  # [n,dh,1]
            u = cos_t * dx + sin_t * dy
            v = -sin_t * dx + cos_t * dy
            g = torch.exp(-0.5 * (u * u / (sw * sw) + v * v / (sh * sh)))
            g = g / g.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-12)
            out = out + g.sum(dim=0)
        out = out / float(boxes.shape[0])
        return out.unsqueeze(0)

    def _gaussian_blur_2d(self, x: torch.Tensor, sigma: float) -> torch.Tensor:
        """Separable Gaussian blur with replicate padding, x [1,1,H,W]."""
        if sigma <= 0:
            return x
        radius = int(math.ceil(3.0 * sigma))
        coords = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
        k = torch.exp(-0.5 * (coords / sigma) ** 2)
        k = k / k.sum()
        x_pad = F.pad(x, (radius, radius, radius, radius), mode="replicate")
        return self._sep_conv_2d(x_pad, k)

    def _boundary_density_single(
        self, boxes: torch.Tensor, dh: int, dw: int
    ) -> torch.Tensor:
        """Candidate 2: per-box 512-raster boundary prior, averaged."""
        device = boxes.device
        boxes = boxes.float()
        if boxes.numel() == 0:
            return torch.zeros((1, dh, dw), dtype=torch.float32, device=device)

        r = self.prior_raster_size
        xs = (torch.arange(r, device=device, dtype=torch.float32) + 0.5) / float(r)
        ys = (torch.arange(r, device=device, dtype=torch.float32) + 0.5) / float(r)
        # edge filter [[-1,-1,-1],[-1,8,-1],[-1,-1,-1]]
        edge_k = torch.tensor(
            [[-1.0, -1.0, -1.0], [-1.0, 8.0, -1.0], [-1.0, -1.0, -1.0]],
            device=device,
            dtype=torch.float32,
        ).view(1, 1, 3, 3)
        # blur sigma is specified in density-grid cells; convert to raster px.
        blur_sigma = self.boundary_blur_sigma * float(r) / float(dh)
        if self.boundary_blur_sigma > 0 and blur_sigma <= 0:
            blur_sigma = 1.0

        out = torch.zeros((dh, dw), device=device, dtype=torch.float32)
        for i in range(boxes.shape[0]):
            cx, cy, w, h, theta = boxes[i].tolist()
            dx = xs.view(1, r) - float(cx)
            dy = ys.view(r, 1) - float(cy)
            c, s = math.cos(float(theta)), math.sin(float(theta))
            u = c * dx + s * dy
            v = -s * dx + c * dy
            # Pixel-centre rasterization of the filled OBB.
            mask = ((u.abs() <= float(w) * 0.5) & (v.abs() <= float(h) * 0.5))
            if not bool(mask.any()):
                g = self._center_density_single(boxes[i : i + 1], dh, dw)
                out = out + g[0]
                continue
            m = mask.float().view(1, 1, r, r)
            m_pad = F.pad(m, (1, 1, 1, 1), mode="replicate")
            edge = torch.abs(F.conv2d(m_pad, edge_k))  # [1,1,r,r]
            if self.boundary_blur_sigma > 0:
                edge = self._gaussian_blur_2d(edge, blur_sigma)
            prior = F.adaptive_avg_pool2d(edge, (dh, dw))  # [1,1,dh,dw]
            prior = prior[0]  # [1,dh,dw]
            total = prior.sum()
            if not torch.isfinite(total) or total <= 1e-12:
                g = self._center_density_single(boxes[i : i + 1], dh, dw)
                out = out + g[0]
            else:
                out = out + prior[0] / total
        out = out / float(boxes.shape[0])
        return out.unsqueeze(0)

    def density_target_from_boxes(
        self, boxes: torch.Tensor, mode: Optional[str] = None
    ) -> torch.Tensor:
        """Build d_t [1,Dh,Dw] from boxes already in N_mod normalized coords.

        ``boxes`` must be the warped targets (sampled/output space), not the
        original N_aug boxes.  The result is detached and per-sample sum=1;
        with no boxes it is all zeros.
        """
        amp_device = boxes.device.type if boxes.device.type in ("cuda", "cpu") else "cpu"
        with torch.no_grad(), torch.autocast(device_type=amp_device, enabled=False):
            dh, dw = self.density_size
            if boxes.numel() == 0:
                device = boxes.device
                return torch.zeros((1, dh, dw), dtype=torch.float32, device=device)
            boxes = boxes.detach().float()
            requested_mode = self.prior if mode is None else str(mode).lower()
            mode = self.PRIOR_ALIASES.get(requested_mode, None)
            if mode is None:
                raise ValueError(
                    f"unsupported density prior mode: {requested_mode!r}"
                )
            if mode == "gaussian":
                return self._center_density_single(boxes, dh, dw)
            if mode == "boundary":
                return self._boundary_density_single(boxes, dh, dw)
            center = self._center_density_single(boxes, dh, dw)
            boundary = self._boundary_density_single(boxes, dh, dw)
            mixed = (1.0 - self.prior_beta) * center + self.prior_beta * boundary
            total = mixed.sum().clamp_min(1e-12)
            return mixed / total

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor, targets=None):
        """Run density prediction, sampling, and (in training) target warping.

        Returns a dict:
          - x: [B,3,H_out,W_out] sampled image (gradients flow to d via grid)
          - grid: [B,2,H_out,W_out] float32 sampling grid (values in [-1,1])
          - density: [B,1,Dh,Dw] spatial-softmax density d
          - in training with targets:
              targets: list of target dicts with boxes mapped to N_mod
              density_target: [B,1,Dh,Dw] box prior d_t (detached)
              density_valid: [B] float32 mask (1 if sample has >=1 box)
        """
        d = self.density_net(x)  # [B,1,Dh,Dw]
        out_hw = self.out_size if self.out_size is not None else tuple(x.shape[-2:])
        grid = self.build_sampling_grid(d, output_size=out_hw)
        grid_nhwc = grid.permute(0, 2, 3, 1)
        if grid_nhwc.dtype != x.dtype:
            grid_for_sample = grid_nhwc.to(dtype=x.dtype)
        else:
            grid_for_sample = grid_nhwc
        x_warped = F.grid_sample(
            x,
            grid_for_sample,
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )
        result = {"x": x_warped, "grid": grid, "density": d}

        if self.training and targets is not None:
            if len(targets) != x.shape[0]:
                raise ValueError(
                    f"targets batch ({len(targets)}) != input batch ({x.shape[0]})"
                )
            warped_targets = []
            priors = []
            valid = []
            dh, dw = d.shape[-2], d.shape[-1]
            amp_device = grid.device.type if grid.device.type in ("cuda", "cpu") else "cpu"
            for i, t in enumerate(targets):
                new_t = dict(t)
                boxes = t.get("boxes")
                if boxes is None:
                    boxes = x.new_zeros((0, 5))
                with torch.autocast(device_type=amp_device, enabled=False):
                    warped_boxes = self.boxes_to_warped(boxes, grid[i].detach())
                new_t["boxes"] = warped_boxes
                warped_targets.append(new_t)
                if warped_boxes.numel() > 0:
                    priors.append(self.density_target_from_boxes(warped_boxes))
                    valid.append(1.0)
                else:
                    priors.append(
                        torch.zeros(
                            (1, dh, dw), dtype=torch.float32, device=grid.device
                        )
                    )
                    valid.append(0.0)
            result["targets"] = warped_targets
            result["density_target"] = torch.stack(priors, dim=0)
            result["density_valid"] = torch.tensor(
                valid, dtype=torch.float32, device=grid.device
            )
        return result
