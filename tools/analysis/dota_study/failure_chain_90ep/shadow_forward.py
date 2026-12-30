#!/usr/bin/env python3
"""Read-only shadow forward for DEIMv2-OBB 90-epoch diagnostic.

Purpose: run the frozen checkpoint through the official deploy model and expose
intermediate stages (E / pre / L0..L5 / final) plus small mechanism signatures
without changing model parameters or outputs.  All amounts are diagnostic;
the official postprocessor output remains the ground truth for AP/final errors.

Run only on local evaluation GPUs, never on 168 training GPUs.
"""
from __future__ import annotations

import math
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[4]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from engine.core import YAMLConfig  # noqa: E402
from engine.deim.deim_decoder import (  # noqa: E402
    shifted_norm_to_physical_rad,
    physical_rad_to_shifted_norm,
)
from engine.deim.dfine_utils import distance2bbox_obb  # noqa: E402
from engine.deim.tiny_query_quota import allocate_tiny_quota_indices  # noqa: E402


def _d(t: torch.Tensor) -> torch.Tensor:
    return t.detach()


def _central_grad_x(f: torch.Tensor) -> torch.Tensor:
    # f: [B,H,W]
    g = torch.empty_like(f)
    if f.shape[-1] >= 2:
        g[..., 1:-1] = (f[..., 2:] - f[..., :-2]) * 0.5
        g[..., 0] = f[..., 1] - f[..., 0]
        g[..., -1] = f[..., -1] - f[..., -2]
    else:
        g.zero_()
    return g


def _central_grad_y(f: torch.Tensor) -> torch.Tensor:
    g = torch.empty_like(f)
    if f.shape[-2] >= 2:
        g[:, 1:-1, :] = (f[:, 2:, :] - f[:, :-2, :]) * 0.5
        g[:, 0, :] = f[:, 1, :] - f[:, 0, :]
        g[:, -1, :] = f[:, -1, :] - f[:, -2, :]
    else:
        g.zero_()
    return g


class ShadowModel:
    """Loads a checkpoint in official deploy mode and records stage tensors."""

    def __init__(self, config_path: str | Path, ckpt_path: str | Path,
                 device: str = "cuda:0"):
        self.device = torch.device(device)
        self.config_path = Path(config_path)
        if not self.config_path.is_absolute():
            self.config_path = REPO / self.config_path
        self.ckpt_path = Path(ckpt_path)
        if not self.ckpt_path.is_absolute():
            self.ckpt_path = REPO / self.ckpt_path
        self.cfg = YAMLConfig(str(self.config_path), resume=None)
        self.ckpt = torch.load(str(self.ckpt_path), map_location="cpu",
                               weights_only=False)
        state = self.ckpt["ema"]["module"] if "ema" in self.ckpt else self.ckpt["model"]
        self.weights_selected = "ema.module" if "ema" in self.ckpt else "model"
        self.cfg.model.load_state_dict(state)
        self.model = self.cfg.model.deploy().to(self.device).eval()
        self.post = self.cfg.postprocessor.deploy().to(self.device).eval()
        self.size_hw = tuple(int(v) for v in self.cfg.yaml_cfg["eval_spatial_size"])

        enc = self.model.encoder
        dec = self.model.decoder
        self.is_d1_sch1 = (getattr(self.model, "resampler", None) is not None
                           and enc.__class__.__name__ != "PBMHybridEncoder"
                           and self.model.resampler.__class__.__name__ == "ResizerNet")
        self.is_d1_sch2 = (getattr(self.model, "resampler", None) is not None
                           and self.model.resampler.__class__.__name__ == "ResamplerNet")
        self.is_d2 = enc.__class__.__name__ == "PBMHybridEncoder"
        self.is_d3 = getattr(dec, "query_refiner", None) is not None
        self.is_d5 = bool(getattr(dec, "tiny_query_quota_enabled", False))
        self.kind_flags = dict(d1_sch1=self.is_d1_sch1, d1_sch2=self.is_d1_sch2,
                               d2=self.is_d2, d3=self.is_d3, d5=self.is_d5)
        self.head_dim = int(getattr(dec, "num_queries", 300))
        self._h: dict[str, Any] = {}
        self._install_hooks()

    # ------------------------------------------------------------------ hooks
    def _install_hooks(self) -> None:
        m = self.model
        dec = m.decoder
        inner = dec.decoder

        def _cap(name: str):
            def hook(mod, inp, out):
                self._h[name] = out
            return hook

        def _capin(name: str):
            def hook(mod, inp):
                self._h[name] = inp[0] if len(inp) == 1 else inp
            return hook

        if getattr(m, "resampler", None) is not None:
            m.resampler.register_forward_pre_hook(_capin("resampler_in"))
            m.resampler.register_forward_hook(_cap("resampler_out"))
        m.backbone.register_forward_pre_hook(_capin("backbone_in"))
        m.backbone.register_forward_hook(_cap("backbone_out"))
        m.encoder.register_forward_pre_hook(_capin("encoder_in"))
        m.encoder.register_forward_hook(_cap("encoder_out"))

        def inner_hook(mod, args, kwargs, out):
            self._h["inner_out"] = out
        inner.register_forward_hook(inner_hook, with_kwargs=True)

        # Raw bbox/angle regression heads for every decoder layer.
        for i, head in enumerate(dec.dec_bbox_head):
            if isinstance(head, nn.Identity):
                continue
            def _bb(mo, inp, out, i=i):
                self._h.setdefault("bbox_raws", []).append((i, _d(out)))
            head.register_forward_hook(_bb)
        angle_heads = getattr(dec, "dec_angle_head", None)
        if angle_heads is not None:
            for i, head in enumerate(angle_heads):
                if isinstance(head, nn.Identity):
                    continue
                def _aa(mo, inp, out, i=i):
                    self._h.setdefault("angle_raws", []).append((i, _d(out)))
                head.register_forward_hook(_aa)

        if getattr(dec, "query_refiner", None) is not None:
            def qr_pre(mod, args):
                self._h["qr_in"] = tuple(_d(a) if torch.is_tensor(a) else a for a in args)
            def qr_post(mod, inp, out):
                self._h["qr_out"] = out
            dec.query_refiner.register_forward_pre_hook(qr_pre)
            dec.query_refiner.register_forward_hook(qr_post)

        # PBM F2->P3 path proxies.
        if self.is_d2:
            try:
                fpn_down = m.encoder.fpn_downsample_convs[1]
                fpn_blk = m.encoder.fpn_blocks[1]
                def _d2down(mod, inp, out):
                    self._h["pbm_f2_down"] = _d(out)
                def _d2cat(mod, inp):
                    a = inp[0] if len(inp) == 1 else inp
                    self._h["pbm_p3_cat"] = _d(a[0] if isinstance(a, (tuple, list)) else a)
                def _d2blk(mod, inp, out):
                    self._h["pbm_p3_block"] = _d(out)
                fpn_down.register_forward_hook(_d2down)
                fpn_blk.register_forward_pre_hook(_d2cat)
                fpn_blk.register_forward_hook(_d2blk)
            except Exception as exc:  # pragma: no cover - surfaced in smoke
                print("[shadow] WARN PBM proxy hooks not installed:", repr(exc), flush=True)

        # Wrap _get_decoder_input to capture E-stage boxes and top-k selection.
        orig_bound = dec._get_decoder_input
        shadow = self

        def wrapped_get_decoder_input(memory, spatial_shapes, denoising_logits=None,
                                      denoising_bbox_unact=None):
            with torch.no_grad():
                if dec.training or dec.eval_spatial_size is None:
                    anchors, valid_mask = dec._generate_anchors(
                        spatial_shapes, device=memory.device)
                else:
                    anchors = dec.anchors
                    valid_mask = dec.valid_mask
                B = memory.shape[0]
                anchors_b = anchors.repeat(B, 1, 1) if B > 1 else anchors
                mem_masked = valid_mask.to(memory.dtype) * memory
                logits = dec.enc_score_head(mem_masked)
                K = dec.num_queries
                if dec.tiny_query_quota_enabled:
                    sel_ind, tiny_mask = allocate_tiny_quota_indices(
                        logits, anchors_b, K,
                        tiny_ratio=dec.tiny_query_ratio,
                        size_threshold=dec.tiny_query_size_threshold)
                    mem_sel, log_sel, anc_sel = dec._select_topk_by_indices(
                        mem_masked, logits, anchors_b, sel_ind)
                    base_ind = torch.topk(logits.max(-1).values, K, dim=-1).indices
                else:
                    sel_ind = torch.topk(logits.max(-1).values, K, dim=-1).indices
                    tiny_mask = None
                    base_ind = None
                    mem_sel, log_sel, anc_sel = dec._select_topk(
                        mem_masked, logits, anchors_b, K)
                enc_unact = dec.enc_bbox_head(mem_sel) + anc_sel
                sig = torch.sigmoid(enc_unact)
                e_phys = torch.cat(
                    [sig[..., :4], shifted_norm_to_physical_rad(sig[..., 4:])], dim=-1)
                sizes = torch.tensor([int(h) * int(w) for h, w in spatial_shapes],
                                     device=sel_ind.device, dtype=torch.long)
                cum = torch.cumsum(sizes, 0)
                nlev = len(spatial_shapes)

                def _levels(ind):
                    return torch.searchsorted(cum, ind.contiguous(), right=True)

                lev = _levels(sel_ind)
                cnt = F.one_hot(lev, nlev).sum(1).float()
                a_sig = torch.sigmoid(anc_sel[..., 2:4])
                thr = float(getattr(dec, "tiny_query_size_threshold", 0.08))
                prior_tiny = a_sig.amax(-1) <= thr + 1e-6
                sel_stats = {
                    "count_levels": cnt,
                    "tiny_prior_count": prior_tiny.sum(-1).float(),
                    "p3_count": (lev == 0).sum(-1).float(),
                }
                if tiny_mask is not None:
                    sel_stats["quota_tiny_count"] = tiny_mask.sum(-1).float()
                if base_ind is not None:
                    base_lev = _levels(base_ind)
                    sel_stats["base_p3_count"] = (base_lev == 0).sum(-1).float()
                    same = (sel_ind.unsqueeze(1) == base_ind.unsqueeze(2)).any(-1)
                    sel_stats["base_overlap_frac"] = same.float().mean(-1)
                    sel_stats["base_overlap_sel"] = same
                # Full selection details for query_traj / mechanism signatures.
                scores_full = logits.max(-1).values
                order = torch.argsort(scores_full, dim=-1, descending=True)
                rank_full = torch.empty_like(order)
                rank_full.scatter_(1, order, torch.arange(
                    order.shape[1], device=order.device).unsqueeze(0).expand_as(order).contiguous())
                sel_stats["sel_ind"] = sel_ind
                sel_stats["sel_level"] = lev
                sel_stats["sel_anchor_wh"] = a_sig.detach()
                sel_logits_full = logits.gather(
                    1, sel_ind.unsqueeze(-1).expand(-1, -1, logits.shape[-1]))
                sel_stats["sel_logit_max"] = sel_logits_full.max(-1).values.detach()
                if sel_logits_full.shape[-1] == 1:
                    sel_stats["sel_cls_prob"] = torch.sigmoid(
                        sel_logits_full.squeeze(-1)).detach()
                else:
                    sel_stats["sel_cls_prob"] = torch.sigmoid(
                        sel_logits_full).amax(-1).detach()
                sel_stats["sel_rank"] = rank_full.gather(1, sel_ind)
                if tiny_mask is not None:
                    grp = torch.where(tiny_mask, torch.ones_like(sel_ind), torch.full_like(sel_ind, 2))
                else:
                    grp = torch.zeros_like(sel_ind)
                sel_stats["sel_group"] = grp
                if tiny_mask is not None:
                    sel_stats["tiny_mask"] = tiny_mask
                shadow._h["e_phys"] = e_phys.detach()
                shadow._h["enc_selection"] = sel_stats
                shadow._h["spatial_shapes"] = [
                    (int(h), int(w)) for h, w in spatial_shapes
                ]
            return orig_bound(memory, spatial_shapes, denoising_logits,
                              denoising_bbox_unact)

        # instance attribute function is not descriptor-bound: call passes the
        # four original positional args directly (no extra self).
        dec._get_decoder_input = wrapped_get_decoder_input

    # ------------------------------------------------------------------ forward
    def forward_batch(self, x: torch.Tensor, orig_sizes: torch.Tensor):
        """Run official forward + postprocessor; return (labels, boxes_px, scores, trace)."""
        self._h = {}
        xd = x.to(self.device).float()
        with torch.no_grad():
            outputs = self.model(xd)
            labels, boxes, scores = self.post(outputs, orig_sizes.to(self.device))
        trace = self._build_trace(outputs, xd)
        return (labels.detach().cpu(), boxes.detach().cpu(),
                scores.detach().cpu(), trace)

    def _build_trace(self, outputs: dict, xd: torch.Tensor) -> dict:
        h = self._h
        dec = self.model.decoder
        inner = dec.decoder
        B = xd.shape[0]

        # ---- decoder layers from pre_bboxes + cumulative raw bbox/angle heads.
        pre_int = h["inner_out"][4].detach()          # [B,Q,5] internal theta
        pre_phys = torch.cat(
            [pre_int[..., :4], shifted_norm_to_physical_rad(pre_int[..., 4:5])], -1)
        raws = sorted(h.get("bbox_raws", []), key=lambda t: t[0])
        araws = sorted(h.get("angle_raws", []), key=lambda t: t[0])
        nlayers = len(raws)
        layers = []
        cum4 = 0
        cum1 = 0
        for j in range(nlayers):
            cum4 = raws[j][1] if j == 0 else cum4 + raws[j][1]
            if araws:
                cum1 = araws[j][1] if j == 0 else cum1 + araws[j][1]
                pred_corners = torch.cat([cum4, cum1], dim=-1)
            else:
                pred_corners = cum4
            distance = dec.integral(pred_corners, inner.project)
            inter = distance2bbox_obb(pre_phys, distance, dec.reg_scale)
            layers.append(inter.detach())
        layer_boxes = torch.stack(layers, dim=1) if layers else None  # [B,L,Q,5]
        final_phys = layers[-1] if layers else outputs["pred_boxes"].detach()

        # parity against inner final internal boxes and outer official pred_boxes
        parity = {}
        if layers:
            final_int_ours = torch.cat(
                [final_phys[..., :4], physical_rad_to_shifted_norm(final_phys[..., 4:])], -1)
            fin_inner = h["inner_out"][0][-1].detach()
            parity["inner_final_max_abs"] = float((final_int_ours - fin_inner).abs().max())
            if not self.is_d1_sch2:
                off = outputs["pred_boxes"].detach()
                d = (final_phys - off).abs()
                # angle is modulo pi
                ang = (final_phys[..., 4] - off[..., 4] + math.pi / 2) % math.pi - math.pi / 2
                parity["outer_final_abs_xywh"] = float(d[..., :4].max())
                parity["outer_final_abs_angle_rad"] = float(ang.abs().max())

        e_phys = h.get("e_phys")
        nmod = None
        if self.is_d1_sch2 and e_phys is not None:
            nmod = {
                "e_boxes_nmod": e_phys.detach(),
                "pre_boxes_nmod": pre_phys.detach(),
                "layer_boxes_nmod": layer_boxes.detach() if layer_boxes is not None else None,
                "final_boxes_nmod": final_phys.detach() if isinstance(final_phys, torch.Tensor) else None,
            }
        # map d1_sch2 stage boxes back to input space; official pred_boxes already mapped.
        if self.is_d1_sch2 and e_phys is not None:
            grid = h["resampler_out"]["grid"]
            rs = self.model.resampler
            def _map_all(bx):
                return torch.stack([rs.boxes_to_input(bx[b], grid[b]) for b in range(B)], 0)
            e_phys = _map_all(e_phys)
            pre_phys = _map_all(pre_phys)
            layer_boxes = torch.stack([_map_all(layer_boxes[:, j]) for j in range(nlayers)], 1)

        # ---- per-image mechanism signatures.
        resizer_stat = None
        if self.is_d1_sch1:
            x_in = h["resampler_in"].float()
            x_out = h["resampler_out"].float()
            naive = F.interpolate(x_in, size=x_out.shape[-2:], mode="bilinear",
                                  align_corners=False)
            resid = x_out - x_in
            base_res = naive - x_in
            rms = lambda t: t.flatten(1).pow(2).mean(1).sqrt()
            grad = lambda t: (
                (t[:, :, 1:, :] - t[:, :, :-1, :]).pow(2).mean(dim=(1, 2, 3))
                + (t[:, :, :, 1:] - t[:, :, :, :-1]).pow(2).mean(dim=(1, 2, 3))
            ).sqrt()
            resizer_stat = {
                "mean_abs_resid": resid.abs().flatten(1).mean(1),
                "rms_resid": rms(resid),
                "rms_naive_resid": rms(base_res),
                "resid_ratio": rms(resid) / (rms(base_res) + 1e-8),
                "grad_out": grad(x_out),
                "grad_in": grad(x_in),
            }

        sch2_stat = None
        sch2_batch = None
        if self.is_d1_sch2:
            df = h["resampler_out"]
            grid = df["grid"].float()
            dens = df["density"].float()
            H, W = grid.shape[-2:]
            sx = (grid[:, 0] + 1.0) * 0.5 * W
            sy = (grid[:, 1] + 1.0) * 0.5 * H
            sx_x, sx_y = _central_grad_x(sx), _central_grad_y(sx)
            sy_x, sy_y = _central_grad_x(sy), _central_grad_y(sy)
            detj = sx_x * sy_y - sx_y * sy_x
            zoom = 1.0 / detj.clamp(min=0.05, max=20.0)
            p = dens.flatten(2).clamp_min(1e-12)
            D = p.shape[-1]
            entropy = (-(p * p.log()).sum(-1) / math.log(D)).squeeze(1)
            peak_ratio = (p.amax(-1) * D).squeeze(1)
            sch2_stat = {
                "entropy_norm": entropy,
                "peak_uniform_ratio": peak_ratio,
                "mean_zoom": zoom.mean(dim=(-2, -1)),
                "frac_zoom_gt_1": (zoom > 1.01).float().mean(dim=(-2, -1)),
                "frac_zoom_lt_1": (zoom < 0.99).float().mean(dim=(-2, -1)),
                "frac_fold": (detj <= 0).float().mean(dim=(-2, -1)),
            }
            sch2_batch = {"grid": grid, "density": dens, "zoom": zoom, "detj": detj}

        pbm_stat = None
        if self.is_d2 and "pbm_f2_down" in h:
            f2 = h["pbm_f2_down"].float()
            cat = h["pbm_p3_cat"].float()
            C = f2.shape[1]
            base = cat[:, :C]
            f2c = cat[:, C:]
            rms = lambda t: t.pow(2).mean(dim=(1, 2, 3)).sqrt()
            rb, rf = rms(base), rms(f2c)
            p3_out = h["pbm_p3_block"].float()
            pbm_stat = {
                "f2_share": rf / (rb + rf + 1e-8),
                "f2_over_base": rf / (rb + 1e-8),
                "p3_cat_rms": rms(cat),
                "p3_out_rms": rms(p3_out),
                "f2_channels": torch.tensor(float(C)),
            }

        qref = None
        if self.is_d3 and "qr_in" in h and "qr_out" in h:
            pre_c, pre_b = h["qr_in"][0], h["qr_in"][1]
            post_c, post_b = h["qr_out"][0], h["qr_out"][1]
            dc = (post_c - pre_c).float()
            c_rms_q = dc.pow(2).mean(-1).sqrt()                  # [B,Q]
            pre_rms_q = pre_c.float().pow(2).mean(-1).sqrt()
            pre_sig = torch.sigmoid(pre_b.float())
            post_sig = torch.sigmoid(post_b.float())
            dxywh = (post_sig[..., :4] - pre_sig[..., :4]) * float(self.size_hw[-1])
            # canonical modulo-pi angle difference in degrees
            dshift = (post_sig[..., 4] - pre_sig[..., 4])
            dsh = (torch.remainder(dshift + 0.5, 1.0) - 0.5) * 180.0
            pre_phys_q = torch.cat(
                [pre_sig[..., :4], shifted_norm_to_physical_rad(pre_sig[..., 4:5])], -1)
            post_phys_q = torch.cat(
                [post_sig[..., :4], shifted_norm_to_physical_rad(post_sig[..., 4:5])], -1)
            iou_diag = []
            for b in range(B):
                try:
                    from geometry import box_iou_matrix
                    mpre = pre_phys_q[b].clone(); mpost = post_phys_q[b].clone()
                    # boxes_to_px: first4 * 1024; theta rad
                    mpre[..., :4] *= 1024.0; mpost[..., :4] *= 1024.0
                    mat = box_iou_matrix(mpre, mpost)
                    iou_diag.append(mat.diagonal())
                except Exception:
                    iou_diag.append(torch.full((pre_phys_q.shape[1],), float("nan")))
            iou_diag = torch.stack(iou_diag, 0)
            qref = {
                "delta_c_rms_q": c_rms_q,
                "pre_c_rms_q": pre_rms_q,
                "delta_box_logit_l2": (post_b.float() - pre_b.float()).pow(2).mean(-1).sqrt(),
                "delta_xywh_px": dxywh.detach(),          # [B,Q,4]
                "delta_theta_deg": dsh.detach(),          # [B,Q]
                "pre_post_iou": iou_diag.detach(),        # [B,Q]
                "post_c_rms_mean": post_c.float().pow(2).mean(-1).sqrt().mean(-1),
                "pre_c_rms_mean": pre_rms_q.mean(-1),
                "delta_c_rms_mean": c_rms_q.mean(-1),
                "delta_c_rel": c_rms_q.mean(-1) / (pre_rms_q.mean(-1) + 1e-8),
                "delta_center_px": dxywh[..., :2].abs().mean(-1).mean(-1),
                "delta_wh_px": dxywh[..., 2:].abs().mean(-1).mean(-1),
                "delta_angle_deg": dsh.abs().mean(-1),
                "pre_post_iou_mean": iou_diag.mean(-1),
            }
            # Reference boxes after QRefiner (normalized, physical theta).
            post_sig_b = torch.sigmoid(post_b.float())
            qr_r_boxes = torch.cat(
                [post_sig_b[..., :4], shifted_norm_to_physical_rad(post_sig_b[..., 4:5])], -1)
        else:
            qr_r_boxes = None

        trace = {
            "e_boxes": _d(e_phys) if e_phys is not None else None,   # [B,Q,5] normalized, input-space physical theta
            "pre_boxes": _d(pre_phys),                               # [B,Q,5]
            "layer_boxes": _d(layer_boxes) if layer_boxes is not None else None,  # [B,L,Q,5]
            "n_eval_layers": nlayers,
            "official_boxes": outputs["pred_boxes"].detach(),        # [B,Q,5] normalized input-space
            "official_labels": outputs["pred_logits"].detach(),      # logits
            "selection": h.get("enc_selection"),
            "seq_parity": parity,
            "resizer": resizer_stat,
            "sch2": sch2_stat,
            "sch2_batch": sch2_batch,
            "pbm": pbm_stat,
            "qref": qref,
            "qr_r_boxes": qr_r_boxes.detach() if qr_r_boxes is not None else None,
            "nmod": nmod,
            "spatial_shapes": h.get("spatial_shapes"),
        }
        return trace

    @torch.no_grad()
    def sch2_gt_stats(self, trace: dict, b: int, gt_norm: torch.Tensor) -> dict:
        """Per-GT densification statistics for d1_sch2 in original input coords.

        gt_norm: [N,5] normalized cx,cy,w,h,theta(physical rad) in original input.
        Returns dict of tensors [N].
        """
        sb = trace["sch2_batch"]
        grid = sb["grid"][b]
        dens = sb["density"][b]
        zoom = sb["zoom"][b]
        rs = self.model.resampler
        gt = gt_norm.to(device=grid.device, dtype=torch.float32)
        out = {}
        if gt.numel() == 0:
            z = torch.zeros(0, device=grid.device)
            return {k: z for k in ("area_ratio", "zoom_center", "density_center_ratio")}
        warped = rs.boxes_to_warped(gt, grid)
        oa = gt[:, 2] * gt[:, 3]
        wa = warped[:, 2] * warped[:, 3]
        out["area_ratio"] = wa / (oa + 1e-8)
        H, W = grid.shape[-2:]
        row = (warped[:, 1] * H).long().clamp(0, H - 1)
        col = (warped[:, 0] * W).long().clamp(0, W - 1)
        out["zoom_center"] = zoom[row, col]
        Dh, Dw = dens.shape[-2:]
        dr = (gt[:, 1] * Dh).long().clamp(0, Dh - 1)
        dc = (gt[:, 0] * Dw).long().clamp(0, Dw - 1)
        out["density_center_ratio"] = dens[0, dr, dc] * float(Dh * Dw)
        return out


def load_shadow(item: dict, tag: str = "last", device: str = "cuda:0") -> ShadowModel:
    """Load a registry item (config + weights dict with best2/last)."""
    cfg = item["config"]
    w = item["weights"]
    ckpt = w[tag] if isinstance(w, dict) else w
    return ShadowModel(cfg, ckpt, device=device)
