"""Optional-prompt interpreter (lightweight).

The Step-2 prompt is optional. Rather than ignore it, we map recognized phrases
to concrete, fast image ops applied to the output frames — so typing
"make it black and white and warmer" actually changes the result, with no
diffusion model. Unrecognized text is reported back, not silently dropped.

Full generative edits ("add sunglasses", "change the background to a beach")
need a diffusion/inpainting model and are the documented heavy extension.
"""
from __future__ import annotations

import cv2
import numpy as np

# style keywords -> stylizer name (applied to the output frames)
_STYLE_WORDS = {
    "ghibli": "ghibli",
    "anime": "anime",
    "cartoon": "cartoon",
    "comic": "cartoon",
    "sketch": "sketch",
    "pencil": "sketch",
    "watercolor": "watercolor",
    "painting": "watercolor",
    "painterly": "watercolor",
}


def interpret_prompt(prompt: str | None) -> dict:
    """Return {'style': name|None, 'ops': [...], 'recognized': [...], 'text': prompt}."""
    result = {"style": None, "ops": [], "recognized": [], "text": prompt or ""}
    if not prompt or not prompt.strip():
        return result
    p = prompt.lower()

    for word, style in _STYLE_WORDS.items():
        if word in p:
            result["style"] = style
            result["recognized"].append(f"style: {style}")
            break

    if any(w in p for w in ("black and white", "b&w", "grayscale", "greyscale", "monochrome")):
        result["ops"].append("grayscale")
        result["recognized"].append("grayscale")
    if "sepia" in p or "vintage" in p:
        result["ops"].append("sepia")
        result["recognized"].append("sepia")
    if any(w in p for w in ("brighter", "brighten", "lighter")):
        result["ops"].append("brighten")
        result["recognized"].append("brighten")
    if any(w in p for w in ("darker", "darken", "moody")):
        result["ops"].append("darken")
        result["recognized"].append("darken")
    if "warm" in p:
        result["ops"].append("warm")
        result["recognized"].append("warmer tone")
    if "cool" in p or "cold" in p:
        result["ops"].append("cool")
        result["recognized"].append("cooler tone")

    return result


def apply_ops(img_bgr: np.ndarray, ops: list[str]) -> np.ndarray:
    out = img_bgr
    for op in ops:
        if op == "grayscale":
            g = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
            out = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        elif op == "sepia":
            k = np.array([[0.272, 0.534, 0.131],
                          [0.349, 0.686, 0.168],
                          [0.393, 0.769, 0.189]])
            out = cv2.transform(out, k).clip(0, 255).astype(np.uint8)
        elif op == "brighten":
            out = cv2.convertScaleAbs(out, alpha=1.15, beta=25)
        elif op == "darken":
            out = cv2.convertScaleAbs(out, alpha=0.85, beta=-20)
        elif op in ("warm", "cool"):
            b, g, r = cv2.split(out.astype(np.int16))
            if op == "warm":
                r = np.clip(r + 20, 0, 255); b = np.clip(b - 15, 0, 255)
            else:
                b = np.clip(b + 20, 0, 255); r = np.clip(r - 15, 0, 255)
            out = cv2.merge([b, g, r]).astype(np.uint8)
    return out
