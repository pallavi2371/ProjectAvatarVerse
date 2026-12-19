"""Strategy 2 — full-person replacement via segment + inpaint (adapter/stub).

Pipeline this adapter is wired for:
  1. Detect + segment the main person   -> SAM / SAM 2 (SAM 2 tracks across frames)
  2. Build a soft mask of that region
  3. Inpaint the region with an SDXL/Flux inpaint pipeline, conditioned on the
     reference identity via IP-Adapter / InstantID

This changes the whole body/wardrobe, not just the face. It is heavier and needs
extra care for video temporal consistency (use SAM 2 mask propagation + a fixed
seed / latent, or a video diffusion backbone).

This class implements the interface and the orchestration shape, but raises a
clear error until the heavy weights are installed. See requirements-heavy.txt.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from .base import PersonReplacer, ReplaceRequest


class SamInpaintReplacer(PersonReplacer):
    name = "sam_inpaint"
    label = "Full-person: SAM + inpaint"
    description = "Segment the whole person and regenerate with the reference identity."

    def __init__(self) -> None:
        super().__init__()
        self._sam = None
        self._inpaint = None
        self._ip_adapter = None

    def available(self) -> tuple[bool, Optional[str]]:
        try:
            import torch  # noqa: F401
            import diffusers  # noqa: F401
            import segment_anything  # noqa: F401
        except Exception:
            return False, "pip install -r requirements-heavy.txt (torch, diffusers, segment-anything)"
        return True, None

    def load(self) -> None:
        if self._loaded:
            return
        # Example wiring (uncomment + point at your weights on a GPU box):
        #
        # import torch
        # from segment_anything import sam_model_registry, SamPredictor
        # from diffusers import AutoPipelineForInpainting
        #
        # sam = sam_model_registry["vit_h"](checkpoint="sam_vit_h_4b8939.pth").to("cuda")
        # self._sam = SamPredictor(sam)
        # self._inpaint = AutoPipelineForInpainting.from_pretrained(
        #     "diffusers/stable-diffusion-xl-1.0-inpainting-0.1",
        #     torch_dtype=torch.float16,
        # ).to("cuda")
        # self._inpaint.load_ip_adapter(
        #     "h94/IP-Adapter", subfolder="sdxl_models",
        #     weight_name="ip-adapter-plus-face_sdxl_vit-h.safetensors",
        # )
        raise NotImplementedError(
            "sam_inpaint is a stub. Install requirements-heavy.txt, download SAM + "
            "SDXL-inpaint + IP-Adapter weights, and fill in load()/replace(). See the "
            "commented example in this file."
        )

    def _person_mask(self, frame: np.ndarray) -> np.ndarray:
        """Return a HxW float mask (1 = person) for the main subject via SAM."""
        raise NotImplementedError

    def replace(self, req: ReplaceRequest) -> np.ndarray:
        self.ensure_loaded()  # raises the guidance error above until implemented
        # mask = self._person_mask(req.frame)
        # embed = self._ip_adapter.encode(req.reference_face)
        # return self._inpaint(image=req.frame, mask_image=mask,
        #                      ip_adapter_image=req.reference_face, ...).images[0]
        raise NotImplementedError
