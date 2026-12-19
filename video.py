"""Video frame extraction + reassembly using imageio's FFMPEG plugin.

Backed by the `imageio-ffmpeg` package, which bundles its own ffmpeg binary — no
system ffmpeg install required. Frames are handled as BGR uint8 numpy arrays to
match the rest of the pipeline (OpenCV convention).

Frames are streamed (read one, process, write one) so memory stays flat even for
long videos.
"""
from __future__ import annotations

from typing import Callable, Iterator

import imageio.v2 as imageio
import numpy as np


def read_frames(path: str) -> tuple[Iterator[np.ndarray], float]:
    """Return (frame_iterator_in_BGR, fps). Uses the FFMPEG plugin explicitly."""
    reader = imageio.get_reader(path, format="FFMPEG")
    meta = reader.get_meta_data()
    fps = float(meta.get("fps", 25.0))

    def _gen() -> Iterator[np.ndarray]:
        try:
            for frame in reader:            # RGB
                yield frame[:, :, ::-1].copy()   # -> BGR
        finally:
            reader.close()

    return _gen(), fps


def process_video(
    in_path: str,
    out_path: str,
    transform: Callable[[np.ndarray, int], np.ndarray],
    progress: Callable[[int], None] | None = None,
) -> None:
    """Apply ``transform(frame_bgr, index) -> frame_bgr`` to every frame and write.

    Audio from the source is not carried over in this POC (would need a second
    ffmpeg mux pass).
    """
    reader = imageio.get_reader(in_path, format="FFMPEG")
    fps = float(reader.get_meta_data().get("fps", 25.0))

    writer = imageio.get_writer(
        out_path,
        format="FFMPEG",
        fps=fps,
        codec="libx264",
        quality=8,
        macro_block_size=None,   # allow odd dimensions without resizing
        pixelformat="yuv420p",   # broad player/browser compatibility
    )
    try:
        wrote = 0
        for i, frame in enumerate(reader):        # RGB
            bgr = frame[:, :, ::-1]
            out = transform(bgr, i)               # BGR in, BGR out
            writer.append_data(out[:, :, ::-1])   # -> RGB for writing
            wrote += 1
            if progress:
                progress(i)
        if wrote == 0:
            raise ValueError("No frames decoded from input video.")
    finally:
        reader.close()
        writer.close()
