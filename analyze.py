"""Lightweight video-context analysis for Step 2.

Samples a handful of frames and reports real, useful facts about the clip so the
app can decide *where* / *whether* to place the avatar:

  * duration, fps, resolution, frame count
  * faces detected across samples + the main (largest) face's position
  * average brightness (a rough "is this a bright product shot or a dark scene")

No GPU, no VLM. A richer semantic understanding (what the ad is about, objects,
actions) is the documented "Full VLM" extension — see README.
"""
from __future__ import annotations

import cv2
import imageio.v2 as imageio
import numpy as np


def _safe_meta(reader):
    meta = reader.get_meta_data()
    fps = float(meta.get("fps", 25.0) or 25.0)
    duration = meta.get("duration")
    size = meta.get("size")  # (w, h)
    return fps, duration, size


def analyze_video(path: str, n_samples: int = 6) -> dict:
    reader = imageio.get_reader(path, format="FFMPEG")
    fps, duration, size = _safe_meta(reader)

    # estimate total frames
    total = None
    if duration:
        total = int(round(duration * fps))
    if not total or total <= 0:
        total = 0
        for _ in reader:            # fall back to counting (short clips only)
            total += 1
            if total > 20000:
                break

    # try to reuse the face detector if the swap model is installed
    detector = None
    try:
        from .models.registry import get_model
        m = get_model("insightface")
        if m.available()[0]:
            detector = m
    except Exception:
        detector = None

    sample_idxs = [
        int(i * (total - 1) / max(1, n_samples - 1)) for i in range(n_samples)
    ] if total > 1 else [0]

    face_counts, brightness, main_face = [], [], None
    w = h = None
    for idx in sample_idxs:
        try:
            frame_rgb = reader.get_data(idx)
        except Exception:
            continue
        h, w = frame_rgb.shape[:2]
        bgr = frame_rgb[:, :, ::-1]
        brightness.append(float(np.mean(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))))
        if detector is not None:
            faces = detector.detect_faces(bgr)
            face_counts.append(len(faces))
            if faces:
                big = max(
                    faces,
                    key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
                )
                bb = [float(x) for x in big.bbox]
                if main_face is None:
                    main_face = {
                        "x": round(bb[0] / w, 3),
                        "y": round(bb[1] / h, 3),
                        "w": round((bb[2] - bb[0]) / w, 3),
                        "h": round((bb[3] - bb[1]) / h, 3),
                    }
    reader.close()

    if size:
        w, h = int(size[0]), int(size[1])

    avg_bright = round(sum(brightness) / len(brightness), 1) if brightness else None
    max_faces = max(face_counts) if face_counts else 0

    # a short human-readable read of the scene
    notes = []
    if detector is None:
        notes.append("Face detector not installed — install insightface to locate faces.")
    elif max_faces == 0:
        notes.append("No face detected in the sampled frames; swap will pass frames through.")
    else:
        notes.append(f"Detected up to {max_faces} face(s); avatar will replace the main one.")
    if avg_bright is not None:
        tone = "bright" if avg_bright > 130 else ("dark" if avg_bright < 70 else "medium")
        notes.append(f"Overall {tone} footage (avg luma {avg_bright}).")

    return {
        "duration_s": round(duration, 2) if duration else None,
        "fps": round(fps, 2),
        "frames": total,
        "width": w,
        "height": h,
        "faces_detected": max_faces,
        "main_face": main_face,
        "avg_brightness": avg_bright,
        "detector": detector is not None,
        "notes": notes,
    }
