"""Strategy 3 — identity-conditioned generation with InstantID (adapter/stub).

InstantID takes a single reference face photo and generates a subject with that
identity, with pose/structure controlled via ControlNet (e.g. face keypoints or
a pose extracted from the source frame). Highest fidelity to the reference
identity; best when you want to *generate* the subject rather than patch a face.

Weights to download (GPU recommended):
  * base: stabilityai/stable-diffusion-xl-base-1.0
  * InstantID: InstantX/InstantID  (ip-adapter.bin + ControlNetModel/)
  * antelopev2 face analysis pack (insightface)

This class implements the interface + orchestration shape and raises a clear
error until the weights/deps are installed. See requirements-heavy.txt.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from .base import PersonReplacer, ReplaceRequest


class InstantIDReplacer(PersonReplacer):
    name = "instantid"
    label = "Identity gen (InstantID)"
    description = "Generate the subject from the reference identity + source pose."

    def __init__(self) -> None:
        super().__init__()
        self._pipe = None
        self._face_app = None

    def available(self) -> tuple[bool, Optional[str]]:
        try:
            import torch  # noqa: F401
            import diffusers  # noqa: F401
            import insightface  # noqa: F401
        except Exception:
            return False, "pip install -r requirements-heavy.txt + download InstantID weights"
        return True, None

    def load(self) -> None:
        if self._loaded:
            return
        # Example wiring (see the official InstantID pipeline_stable_diffusion_xl_instantid):
        #
        # import torch
        # from insightface.app import FaceAnalysis
        # from diffusers.models import ControlNetModel
        #
        # self._face_app = FaceAnalysis(name="antelopev2",
        #     providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        # self._face_app.prepare(ctx_id=0, det_size=(640, 640))
        # controlnet = ControlNetModel.from_pretrained("InstantX/InstantID",
        #     subfolder="ControlNetModel", torch_dtype=torch.float16)
        # self._pipe = StableDiffusionXLInstantIDPipeline.from_pretrained(
        #     "stabilityai/stable-diffusion-xl-base-1.0",
        #     controlnet=controlnet, torch_dtype=torch.float16).to("cuda")
        # self._pipe.load_ip_adapter_instantid("InstantX/InstantID/ip-adapter.bin")
        raise NotImplementedError(
            "instantid is a stub. Install requirements-heavy.txt, download InstantID + "
            "SDXL + antelopev2 weights, and fill in load()/replace(). See the commented "
            "example in this file."
        )

    def replace(self, req: ReplaceRequest) -> np.ndarray:
        self.ensure_loaded()  # raises the guidance error above until implemented
        # faces = self._face_app.get(req.reference_face)
        # emb = faces[0].normed_embedding
        # kps = draw_kps(req.frame)   # pose control from the source frame
        # return self._pipe(prompt=req.options.get("prompt", "a person, promotional photo"),
        #                   image_embeds=emb, image=kps, ...).images[0]
        raise NotImplementedError
