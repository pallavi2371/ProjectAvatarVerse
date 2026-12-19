"""Strategy 1 — face-only swap using InsightFace `inswapper_128`.

Keeps the original body / wardrobe / pose / lighting and replaces just the face
with the reference identity. This is the cheapest, most temporally-stable option
and the recommended starting point.

First use downloads:
  * detector/recognition pack `buffalo_l` (via insightface model zoo)
  * the swapper `inswapper_128.onnx`

The swapper weight is not redistributed by insightface's auto-downloader in all
versions. Set env `INSWAPPER_PATH` to a local `inswapper_128.onnx`, or drop it in
`~/.insightface/models/`. See README for sources.
"""
from __future__ import annotations

import os
from typing import Optional

import numpy as np

from .base import PersonReplacer, ReplaceRequest


class InsightFaceSwapper(PersonReplacer):
    name = "insightface"
    label = "Face swap (InsightFace)"
    description = "Replace only the face; keep the original body & scene. Fast, CPU-ok."

    def __init__(self) -> None:
        super().__init__()
        self._analyzer = None
        self._swapper = None
        self._ref_face_cache: dict[int, object] = {}

    # -- availability -------------------------------------------------------
    def available(self) -> tuple[bool, Optional[str]]:
        try:
            import insightface  # noqa: F401
        except Exception:  # pragma: no cover - env dependent
            return False, "pip install insightface onnxruntime"
        return True, None

    # -- loading ------------------------------------------------------------
    def load(self) -> None:
        if self._loaded:
            return
        import insightface
        from insightface.app import FaceAnalysis

        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self._analyzer = FaceAnalysis(name="buffalo_l", providers=providers)
        self._analyzer.prepare(ctx_id=0, det_size=(640, 640))

        swapper_path = os.environ.get("INSWAPPER_PATH")
        if swapper_path and os.path.exists(swapper_path):
            self._swapper = insightface.model_zoo.get_model(
                swapper_path, providers=providers
            )
        else:
            # tries the model zoo / cache; will raise a clear error if missing
            self._swapper = insightface.model_zoo.get_model(
                "inswapper_128.onnx", download=True, providers=providers
            )
        self._loaded = True

    # -- public detection (used by video context analysis) -----------------
    def detect_faces(self, img: np.ndarray) -> list:
        """Return detected faces (insightface Face objects) for an image.

        Loads only what's needed; safe to call for analysis without swapping.
        """
        self.ensure_loaded()
        return self._analyzer.get(img)

    # -- helpers ------------------------------------------------------------
    def _largest_face(self, img: np.ndarray):
        faces = self._analyzer.get(img)
        if not faces:
            return None
        # main subject == biggest detected face
        return max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))

    def _reference_embedding(self, reference_face: np.ndarray):
        key = id(reference_face)
        if key not in self._ref_face_cache:
            face = self._largest_face(reference_face)
            if face is None:
                raise ValueError("No face detected in the reference image.")
            self._ref_face_cache[key] = face
        return self._ref_face_cache[key]

    # -- main ---------------------------------------------------------------
    def replace(self, req: ReplaceRequest) -> np.ndarray:
        self.ensure_loaded()
        ref = self._reference_embedding(req.reference_face)

        frame = req.frame
        targets = self._analyzer.get(frame)
        if not targets:
            return frame  # nothing to swap in this frame; pass through

        swap_all = bool(req.options.get("swap_all_faces", False))
        if not swap_all:
            targets = [max(
                targets,
                key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
            )]

        out = frame
        for tgt in targets:
            out = self._swapper.get(out, tgt, ref, paste_back=True)
        return out
