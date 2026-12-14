"""Grad-CAM (Selvaraju et al., 2017): highlights the image regions that drove a prediction."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from matplotlib import colormaps
from PIL import Image


class GradCAM:
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self._acts = None
        self._grads = None
        self._handles = [
            target_layer.register_forward_hook(self._save_acts),
            target_layer.register_full_backward_hook(self._save_grads),
        ]

    def _save_acts(self, _m, _i, out):
        self._acts = out.detach()

    def _save_grads(self, _m, _gi, go):
        self._grads = go[0].detach()

    def __call__(self, x: torch.Tensor, class_idx: int | None = None) -> tuple[np.ndarray, int]:
        """x: (1, 3, H, W). Returns (heatmap in [0, 1] of shape (H, W), class index explained)."""
        self.model.eval()
        x = x.clone().requires_grad_(True)
        logits = self.model(x)
        if class_idx is None:
            class_idx = int(logits.argmax(1).item())
        self.model.zero_grad(set_to_none=True)
        logits[0, class_idx].backward()

        weights = self._grads.mean(dim=(2, 3), keepdim=True)          # GAP over gradients
        cam = F.relu((weights * self._acts).sum(1, keepdim=True))      # weighted sum of maps
        cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        cam = cam / cam.max() if cam.max() > 0 else cam
        return cam.cpu().numpy(), class_idx

    def remove(self) -> None:
        for h in self._handles:
            h.remove()


def overlay(image: Image.Image, cam: np.ndarray, alpha: float = 0.4) -> Image.Image:
    """Blend a Grad-CAM heatmap over the original image."""
    base = image.convert("RGB")
    heat = (colormaps["jet"](cam)[..., :3] * 255).astype(np.uint8)
    heat = Image.fromarray(heat).resize(base.size, Image.BILINEAR)
    return Image.blend(base, heat, alpha)
