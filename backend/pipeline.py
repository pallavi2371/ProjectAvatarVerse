"""Orchestration: run a chosen model over an image or a video file.

Optional avatar styling:
  * ``style``          — stylize the reference face before swapping (the "avatar").
  * ``stylize_output`` — also apply the style to each output frame, so the final
                         media actually takes on the animated/Ghibli look.
"""
from __future__ import annotations

import os

import cv2
import numpy as np

from .models.base import ReplaceRequest
from .models.registry import get_model
from .prompt_ops import apply_ops, interpret_prompt
from .stylizers import get_stylizer
from .video import process_video

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".avi", ".webm", ".mkv"}


def is_video(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in VIDEO_EXTS


def _imread(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not read image: {path}")
    return img


def _get_stylizer_or_none(style: str | None):
    """Return a loaded stylizer, or None for 'original'/empty. Validates availability."""
    if not style or style == "original":
        return None
    sty = get_stylizer(style)
    usable, reason = sty.available()
    if not usable:
        raise RuntimeError(f"Style '{style}' unavailable: {reason}")
    sty.ensure_loaded()
    return sty


def stylize_image(reference_path: str, style: str, output_path: str) -> str:
    """Render just the avatar preview (reference face -> stylized) and save it."""
    sty = _get_stylizer_or_none(style)
    img = _imread(reference_path)
    out = sty.stylize(img) if sty else img
    cv2.imwrite(output_path, out)
    return output_path


def run_job(
    model_name: str,
    input_path: str,
    reference_path: str,
    output_path: str,
    options: dict | None = None,
    progress: callable | None = None,
) -> str:
    """Run replacement and return the output path."""
    options = options or {}
    style = options.get("style")
    stylize_output = bool(options.get("stylize_output", False))
    prompt = interpret_prompt(options.get("prompt"))

    model = get_model(model_name)
    usable, reason = model.available()
    if not usable:
        raise RuntimeError(f"Model '{model_name}' unavailable: {reason}")
    model.ensure_loaded()

    stylizer = _get_stylizer_or_none(style)
    # a style named in the prompt drives the *output* look (e.g. "make it ghibli")
    prompt_stylizer = _get_stylizer_or_none(prompt["style"]) if prompt["style"] else None

    # the avatar: stylized reference is what gets swapped in
    reference = _imread(reference_path)
    if stylizer is not None:
        reference = stylizer.stylize(reference)

    def apply(frame: np.ndarray) -> np.ndarray:
        req = ReplaceRequest(frame=frame, reference_face=reference, options=options)
        out = model.replace(req)
        if stylizer is not None and stylize_output:
            out = stylizer.stylize(out)
        if prompt_stylizer is not None:
            out = prompt_stylizer.stylize(out)
        if prompt["ops"]:
            out = apply_ops(out, prompt["ops"])
        return out

    if is_video(input_path):
        process_video(input_path, output_path, lambda f, i: apply(f), progress=progress)
    else:
        cv2.imwrite(output_path, apply(_imread(input_path)))

    return output_path
