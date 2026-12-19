"""Common interface every person-replacement model implements.

The web app and video pipeline only ever talk to this interface, so swapping
between Strategy 1/2/3 models is a one-line change in the registry.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class ReplaceRequest:
    """A single image replacement request.

    Images are BGR uint8 numpy arrays (OpenCV convention).
    """

    frame: np.ndarray                 # the promo image / a single video frame
    reference_face: np.ndarray        # the person to put into the frame
    options: dict = field(default_factory=dict)  # model-specific knobs


class PersonReplacer:
    """Base class for all replacement strategies.

    Implementations should be lazy: do heavy model loading in ``load()`` (called
    once), not in ``__init__``, so listing available models stays cheap.
    """

    #: short id used in the registry / UI
    name: str = "base"
    #: human-readable label shown in the UI
    label: str = "Base"
    #: one-line description shown in the UI
    description: str = ""

    def __init__(self) -> None:
        self._loaded = False

    def load(self) -> None:
        """Load weights. Override in subclasses. Idempotent."""
        self._loaded = True

    def available(self) -> tuple[bool, Optional[str]]:
        """Return (is_usable, reason_if_not). Cheap check, no heavy loading.

        Used by the UI to grey out models whose weights/deps are missing.
        """
        return True, None

    def replace(self, req: ReplaceRequest) -> np.ndarray:
        """Return a new BGR frame with the subject replaced. Must be overridden."""
        raise NotImplementedError

    # convenience -----------------------------------------------------------
    def ensure_loaded(self) -> None:
        if not self._loaded:
            self.load()
