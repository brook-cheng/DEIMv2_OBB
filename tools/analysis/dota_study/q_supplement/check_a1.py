"""Explain the A1 probiou residual: is it the normalized-coord eps floor?"""
import sys
import torch
from pathlib import Path
REPO = Path("/mnt/d/cx/thired/deimv2_daod")
sys.path.insert(0, str(REPO))
from engine.deim.obb_ops import probiou

# identical box -> probiou should be 1
for name, scale in (("norm", 1.0 / 1024.0), ("phys", 1.0)):
    b = torch.tensor([[500 * scale, 500 * scale, 64 * scale, 32 * scale, 0.3]])
    p = float(probiou(b, b)[0, 0])
    p8 = float(probiou(b, b, eps=1e-8)[0, 0])
    print(f"{name}: identical probiou eps1e-7={p:.6f} eps1e-8={p8:.6f}  loss={1-p:.6f}")
