"""Model registry — maps a short id to a PersonReplacer instance.

Add a new strategy by importing its class and adding one line to ``_MODELS``.
Instances are created lazily and cached; heavy weights only load on first use.
"""
from __future__ import annotations

from typing import Dict

from .base import PersonReplacer
from .face_swap_insightface import InsightFaceSwapper
from .instantid import InstantIDReplacer
from .sam_inpaint import SamInpaintReplacer

_MODEL_CLASSES = [
    InsightFaceSwapper,
    SamInpaintReplacer,
    InstantIDReplacer,
]

_INSTANCES: Dict[str, PersonReplacer] = {}


def _instance(cls) -> PersonReplacer:
    if cls.name not in _INSTANCES:
        _INSTANCES[cls.name] = cls()
    return _INSTANCES[cls.name]


def get_model(name: str) -> PersonReplacer:
    for cls in _MODEL_CLASSES:
        if cls.name == name:
            return _instance(cls)
    raise KeyError(f"Unknown model '{name}'. Available: {[c.name for c in _MODEL_CLASSES]}")


def list_models() -> list[dict]:
    """Describe every model for the UI, including whether it's usable right now."""
    out = []
    for cls in _MODEL_CLASSES:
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
