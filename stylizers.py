"""Avatar stylizers — turn a reference face into a stylized "avatar".

Same pluggable shape as the person-replacement models: a common `Stylizer`
interface + a registry, so the UI can list styles and the pipeline can apply one
by name.

Two tiers:
  * **Instant (OpenCV)** — cartoon / sketch / watercolor. No downloads, CPU-fast,
    and they preserve facial geometry so face detection still works if the
    stylized image is used as a swap reference.
  * **Neural (AnimeGANv2, ONNX)** — `ghibli` (Hayao) and `anime` (Shinkai) give a
    true animation look. They need a one-time model download; set the path via
    env (`ANIMEGAN_HAYAO_PATH` / `ANIMEGAN_SHINKAI_PATH`) or let it try to fetch
    to ~/.cache/subject-swap/. Falls back to "needs setup" if unavailable.
  * **Diffusion (stub)** — `sd_ghibli`, highest quality, needs requirements-heavy.

Note: feeding a heavily stylized reference into InsightFace can fail face
detection, and the swapper outputs photoreal faces regardless. For a genuinely
animated *result*, also apply the style to the output frames (pipeline supports
this via `stylize_output`).
"""
from __future__ import annotations

import os
import urllib.request
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

CACHE_DIR = Path(os.path.expanduser("~/.cache/subject-swap"))


# --------------------------------------------------------------------------- #
# base + registry
# --------------------------------------------------------------------------- #
class Stylizer:
    name: str = "base"
    label: str = "Base"
    description: str = ""

    def __init__(self) -> None:
        self._loaded = False

    def available(self) -> tuple[bool, Optional[str]]:
        return True, None

    def load(self) -> None:
        self._loaded = True

    def ensure_loaded(self) -> None:
        if not self._loaded:
            self.load()

    def stylize(self, img_bgr: np.ndarray) -> np.ndarray:
        raise NotImplementedError


# --------------------------------------------------------------------------- #
# instant OpenCV stylizers (always available)
# --------------------------------------------------------------------------- #
class OriginalStylizer(Stylizer):
    name = "original"
    label = "Original (no style)"
    description = "Use the reference photo as-is."

    def stylize(self, img_bgr: np.ndarray) -> np.ndarray:
        return img_bgr


class CartoonStylizer(Stylizer):
    name = "cartoon"
    label = "Cartoon"
    description = "Flat colors + inked edges. Instant, keeps facial structure."

    def stylize(self, img_bgr: np.ndarray) -> np.ndarray:
        color = img_bgr
        for _ in range(2):  # smooth colors while keeping edges
            color = cv2.bilateralFilter(color, d=9, sigmaColor=75, sigmaSpace=75)
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.medianBlur(gray, 7)
        edges = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 9
        )
        edges = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        # quantize colors for a flatter, animated feel
        quant = (color // 24) * 24
        return cv2.bitwise_and(quant, edges)


class PencilSketchStylizer(Stylizer):
    name = "sketch"
    label = "Pencil sketch"
    description = "Grayscale hand-drawn look."

    def stylize(self, img_bgr: np.ndarray) -> np.ndarray:
        gray, _ = cv2.pencilSketch(img_bgr, sigma_s=60, sigma_r=0.07, shade_factor=0.05)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


class WatercolorStylizer(Stylizer):
    name = "watercolor"
    label = "Watercolor / painterly"
    description = "Soft painted look (a light animated-film vibe)."

    def stylize(self, img_bgr: np.ndarray) -> np.ndarray:
        return cv2.stylization(img_bgr, sigma_s=60, sigma_r=0.45)


# --------------------------------------------------------------------------- #
# neural AnimeGANv2 (ONNX) — real Ghibli / anime look
# --------------------------------------------------------------------------- #
class AnimeGANStylizer(Stylizer):
    """Generic AnimeGANv2 ONNX runner. Subclasses set the weight source."""

    env_var: str = ""
    download_url: str = ""      # optional best-effort fetch
    weight_filename: str = ""

    def __init__(self) -> None:
        super().__init__()
        self._sess = None
        self._in = None
        self._out = None
        self._layout = "nhwc"          # 'nhwc' (TF) or 'nchw' (PyTorch export)
        self._fixed = None             # (w, h) if the model wants a fixed size

    # -- weight resolution --------------------------------------------------
    def _resolve_path(self) -> Optional[str]:
        env = os.environ.get(self.env_var)
        if env and os.path.exists(env):
            return env
        cached = CACHE_DIR / self.weight_filename
        if cached.exists():
            return str(cached)
        return None

    def _try_download(self) -> Optional[str]:
        if not self.download_url:
            return None
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        dest = CACHE_DIR / self.weight_filename
        try:
            urllib.request.urlretrieve(self.download_url, dest)
            return str(dest)
        except Exception:
            if dest.exists():
                dest.unlink(missing_ok=True)
            return None

    def available(self) -> tuple[bool, Optional[str]]:
        try:
            import onnxruntime  # noqa: F401
        except Exception:
            return False, "pip install onnxruntime"
        if self._resolve_path() is None and not self.download_url:
            return False, f"set {self.env_var} to a {self.weight_filename} file"
        return True, None

    # -- load ---------------------------------------------------------------
    def load(self) -> None:
        if self._loaded:
            return
        import onnxruntime as ort

        path = self._resolve_path() or self._try_download()
        if path is None:
            raise NotImplementedError(
                f"AnimeGAN weight missing. Set {self.env_var} to a local "
                f"{self.weight_filename}, or make {self.download_url or '<no url>'} "
                "reachable. See README for sources."
            )
        self._sess = ort.InferenceSession(
            path, providers=["CPUExecutionProvider"]
        )
        inp = self._sess.get_inputs()[0]
        self._in = inp.name
        self._out = self._sess.get_outputs()[0].name

        # auto-detect layout: NCHW has channels at dim 1, NHWC at the last dim
        shape = inp.shape  # e.g. [1,3,512,512] or [1,'unk','unk',3]
        if shape[1] == 3:
            self._layout = "nchw"
            if isinstance(shape[3], int) and isinstance(shape[2], int):
                self._fixed = (shape[3], shape[2])  # (w, h)
        else:  # channels last
            self._layout = "nhwc"
            if isinstance(shape[2], int) and isinstance(shape[1], int):
                self._fixed = (shape[2], shape[1])
        self._loaded = True

    # -- inference (standard AnimeGANv2 pre/post-processing) ---------------
    def stylize(self, img_bgr: np.ndarray) -> np.ndarray:
        self.ensure_loaded()
        h, w = img_bgr.shape[:2]

        if self._fixed:
            # Fixed-size models (e.g. face-paint 512x512) MUST NOT be fed a
            # stretched image or the result is distorted. Letterbox to the model
            # size preserving aspect ratio, then crop the same region back.
            nw, nh = self._fixed
            scale = min(nw / w, nh / h)
            rw, rh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
            ox, oy = (nw - rw) // 2, (nh - rh) // 2
            canvas = np.full((nh, nw, 3), 255, np.uint8)  # white pad
            canvas[oy:oy + rh, ox:ox + rw] = cv2.resize(img_bgr, (rw, rh))
            proc = canvas
        else:  # dynamic models want dims that are multiples of 32; no distortion
            nw, nh = (w - w % 32) or 32, (h - h % 32) or 32
            proc = cv2.resize(img_bgr, (nw, nh))
            ox = oy = 0
            rw, rh = nw, nh

        rgb = cv2.cvtColor(proc, cv2.COLOR_BGR2RGB)
        x = (rgb.astype(np.float32) / 127.5) - 1.0
        if self._layout == "nchw":
            x = np.transpose(x, (2, 0, 1))     # HWC -> CHW
        x = np.expand_dims(x, 0)

        y = self._sess.run([self._out], {self._in: x})[0][0]
        if self._layout == "nchw":
            y = np.transpose(y, (1, 2, 0))     # CHW -> HWC
        y = ((y + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
        out = cv2.cvtColor(y, cv2.COLOR_RGB2BGR)
        out = out[oy:oy + rh, ox:ox + rw]      # drop the letterbox padding
        return cv2.resize(out, (w, h))


class GhibliStylizer(AnimeGANStylizer):
    name = "ghibli"
    label = "Ghibli (AnimeGAN · Hayao)"
    description = "Studio-Ghibli / Miyazaki animation style. Auto-downloads once (~8 MB)."
    env_var = "ANIMEGAN_HAYAO_PATH"
    weight_filename = "animeganv2_hayao.onnx"
    download_url = os.environ.get(
        "ANIMEGAN_HAYAO_URL",
        "https://huggingface.co/vumichien/AnimeGANv2_Hayao/resolve/main/AnimeGANv2_Hayao.onnx",
    )


class AnimeStylizer(AnimeGANStylizer):
    name = "anime"
    label = "Anime portrait (AnimeGAN · face-paint)"
    description = "Clean anime-portrait avatar, tuned for faces. Auto-downloads once (~8 MB)."
    env_var = "ANIMEGAN_FACEPAINT_PATH"
    weight_filename = "face_paint_512_v2.onnx"
    download_url = os.environ.get(
        "ANIMEGAN_FACEPAINT_URL",
        "https://huggingface.co/akhaliq/AnimeGANv2-ONNX/resolve/main/face_paint_512_v2_0.onnx",
    )


# --------------------------------------------------------------------------- #
# diffusion stub — highest fidelity Ghibli via SD img2img + LoRA
# --------------------------------------------------------------------------- #
class SDGhibliStylizer(Stylizer):
    name = "sd_ghibli"
    label = "Ghibli HQ (SD img2img · stub)"
    description = "Diffusion img2img with a Ghibli LoRA. Highest quality, GPU."

    def available(self) -> tuple[bool, Optional[str]]:
        try:
            import torch  # noqa: F401
            import diffusers  # noqa: F401
        except Exception:
            return False, "pip install -r requirements-heavy.txt"
        return True, None

    def stylize(self, img_bgr: np.ndarray) -> np.ndarray:
        raise NotImplementedError(
            "sd_ghibli is a stub. Wire an SDXL img2img pipeline with a Ghibli LoRA "
            "(strength ~0.5-0.65) here. See requirements-heavy.txt."
        )


# --------------------------------------------------------------------------- #
# registry
# --------------------------------------------------------------------------- #
_STYLE_CLASSES = [
    OriginalStylizer,
    CartoonStylizer,
    PencilSketchStylizer,
    WatercolorStylizer,
    GhibliStylizer,
    AnimeStylizer,
    SDGhibliStylizer,
]
_INSTANCES: dict[str, Stylizer] = {}


def _instance(cls) -> Stylizer:
    if cls.name not in _INSTANCES:
        _INSTANCES[cls.name] = cls()
    return _INSTANCES[cls.name]


def get_stylizer(name: str) -> Stylizer:
    for cls in _STYLE_CLASSES:
        if cls.name == name:
            return _instance(cls)
    raise KeyError(f"Unknown style '{name}'. Available: {[c.name for c in _STYLE_CLASSES]}")


def list_styles() -> list[dict]:
    out = []
    for cls in _STYLE_CLASSES:
        inst = _instance(cls)
        usable, reason = inst.available()
        out.append({
            "name": cls.name,
            "label": cls.label,
            "description": cls.description,
            "available": usable,
            "requires": reason,
        })
    return out
