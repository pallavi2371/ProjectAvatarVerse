"""Realistic 3D avatar builder — crop the person, then synthesize left/front/right
profile views via a pluggable 3D engine.

Design mirrors the model/stylizer registries: one `Avatar3DBuilder` interface,
several engine adapters you can pick between. Per your request, all engines are
wired so you can try each and keep the one that works best:

  * `cutout`   — person segmentation only (rembg / U2Net). WORKS NOW on CPU.
                 Produces the head-to-toe FRONT view. Side profiles need a real
                 3D engine (this is honest — a flat cutout has no side geometry).
  * `triposr`  — TripoSR single-image -> 3D mesh, rendered at yaw -90/0/+90.
                 Real geometry & real profiles. Runs on CPU (slow) or GPU.
                 Needs `torch` + `tsr` + weights -> otherwise "needs setup".
  * `cloud`    — hosted API (e.g. Replicate running TripoSR / SV3D / Zero123).
                 Realistic & fast without a local GPU, but uploads the photo to a
                 third party. Needs `replicate` + `REPLICATE_API_TOKEN`.

Version types (what the dropdown offers): "realistic", plus 3D-stylized
"pixar" / "anime3d". Stylized variants stylize the cutout *before* 3D so the
resulting avatar is genuinely a stylized 3D model, not a flat filter.
"""
from __future__ import annotations

import base64
import os
from typing import Optional

import cv2
import numpy as np

VERSION_TYPES = [
    {"name": "realistic", "label": "Realistic"},
    {"name": "pixar", "label": "Pixar-style 3D"},
    {"name": "anime3d", "label": "Anime 3D"},
]

# version -> stylizer applied to the cutout ('realistic' = none).
# ghibli (full-image AnimeGAN) suits a full-body cutout better than the face-only model.
VERSION_STYLE = {"pixar": "cartoon", "anime3d": "ghibli"}

_rembg_session = None


# --------------------------------------------------------------------------- #
# segmentation (works now)
# --------------------------------------------------------------------------- #
def cutout_person(img_bgr: np.ndarray) -> np.ndarray:
    """Return a BGRA cutout of the main person (transparent background)."""
    global _rembg_session
    from rembg import new_session, remove
    if _rembg_session is None:
        _rembg_session = new_session("u2net")
    out = remove(img_bgr, session=_rembg_session)  # BGRA
    if out.shape[2] == 3:  # safety
        out = cv2.cvtColor(out, cv2.COLOR_BGR2BGRA)
    return out


def _on_background(bgra: np.ndarray, bg=(24, 26, 34)) -> np.ndarray:
    """Composite a BGRA cutout onto a solid background -> BGR."""
    if bgra.shape[2] == 3:
        return bgra
    alpha = bgra[:, :, 3:4].astype(np.float32) / 255.0
    fg = bgra[:, :, :3].astype(np.float32)
    canvas = np.zeros_like(fg)
    canvas[:] = bg[::-1]  # bg given RGB-ish; store BGR
    out = fg * alpha + canvas * (1 - alpha)
    return out.astype(np.uint8)


def _to_dataurl(img_bgr_or_bgra: np.ndarray) -> str:
    ext = ".png"
    ok, buf = cv2.imencode(ext, img_bgr_or_bgra)
    data = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/png;base64,{data}"


# ---- helpers for parsing hosted-API (Replicate) output ----
def _collect_sources(output) -> list:
    """Flatten a Replicate output into a list of URLs / file-like / bytes.

    The SDK may return a str URL, a list of them, FileOutput objects (with a
    ``.url`` and ``.read()``), or a dict with an images/output field.
    """
    if output is None:
        return []
    if isinstance(output, dict):
        for k in ("images", "output", "views", "renders", "video"):
            if k in output:
                return _collect_sources(output[k])
        return []
    if isinstance(output, (list, tuple)):
        out = []
        for o in output:
            out.extend(_collect_sources(o))
        return out
    if isinstance(output, (str, bytes)):
        return [output]
    # FileOutput-like
    if hasattr(output, "url"):
        return [output.url]
    return [output]


def _fetch_image(src):
    """Return a BGR image from a URL / file-like / bytes source, or None."""
    import urllib.request

    try:
        if isinstance(src, bytes):
            data = src
        elif hasattr(src, "read"):
            data = src.read()
        else:  # URL string
            with urllib.request.urlopen(str(src), timeout=60) as r:
                data = r.read()
        arr = np.frombuffer(data, np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception:
        return None


def _views_from_video(url: str) -> dict:
    """Extract front/left/right frames from a turntable orbit video."""
    import tempfile
    import urllib.request

    import imageio.v2 as imageio

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tf:
        with urllib.request.urlopen(url, timeout=120) as r:
            tf.write(r.read())
        path = tf.name
    reader = imageio.get_reader(path, format="FFMPEG")
    frames = [f[:, :, ::-1] for f in reader]  # RGB->BGR
    reader.close()
    if not frames:
        raise RuntimeError("Empty turntable video from Replicate.")
    n = len(frames)
    return {
        "front": _to_dataurl(frames[0]),
        "left": _to_dataurl(frames[round(n / 4) % n]),
        "right": _to_dataurl(frames[round(3 * n / 4) % n]),
        "note": f"Extracted front/left/right from a {n}-frame orbit video.",
    }


# --------------------------------------------------------------------------- #
# base + registry
# --------------------------------------------------------------------------- #
class Avatar3DBuilder:
    name = "base"
    label = "Base"
    description = ""
    supports_profiles = False  # can it produce true left/right views?

    def available(self) -> tuple[bool, Optional[str]]:
        return True, None

    def build(self, cutout_bgra: np.ndarray, version: str = "realistic") -> dict:
        """Return {'front':dataurl,'left':dataurl|None,'right':dataurl|None,'note':str}."""
        raise NotImplementedError


class CutoutBuilder(Avatar3DBuilder):
    name = "cutout"
    label = "Cutout (front only) — works now"
    description = "Crops you out head-to-toe. Real front view; side profiles need a 3D engine."
    supports_profiles = False

    def available(self):
        try:
            import rembg  # noqa: F401
        except Exception:
            return False, "pip install rembg"
        return True, None

    def build(self, cutout_bgra, version="realistic"):
        front = _on_background(cutout_bgra)
        return {
            "front": _to_dataurl(front),
            "left": None,
            "right": None,
            "note": "Front cutout only. Pick the TripoSR or Cloud engine for true "
                    "left/right profiles.",
        }


class TripoSRBuilder(Avatar3DBuilder):
    name = "triposr"
    label = "TripoSR (local 3D mesh)"
    description = "Single image → 3D mesh, rendered at -90°/0°/+90°. CPU (slow) or GPU."
    supports_profiles = True

    def __init__(self):
        self._model = None

    def _ensure_path(self):
        import sys
        default = os.path.join(
            os.path.dirname(os.path.dirname(__file__)), "third_party", "TripoSR"
        )
        p = os.environ.get("TRIPOSR_PATH", default)
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)

    def available(self):
        try:
            import torch  # noqa: F401
        except Exception:
            return False, "pip install torch"
        self._ensure_path()
        try:
            import tsr  # noqa: F401
        except Exception:
            return False, "clone TripoSR to third_party/TripoSR (see README)"
        return True, None

    def _load(self):
        if self._model is not None:
            return
        import torch
        from tsr.system import TSR
        model = TSR.from_pretrained(
            "stabilityai/TripoSR", config_name="config.yaml", weight_name="model.ckpt"
        )
        model.renderer.set_chunk_size(int(os.environ.get("TRIPOSR_CHUNK", "8192")))
        model.to("cuda" if torch.cuda.is_available() else "cpu")
        self._model = model

    def build(self, cutout_bgra, version="realistic"):
        self._ensure_path()
        import torch
        from PIL import Image
        from tsr.utils import resize_foreground

        self._load()
        device = "cuda" if torch.cuda.is_available() else "cpu"

        # BGRA cutout -> RGB on neutral gray (TripoSR's expected preprocessing)
        rgba = cv2.cvtColor(cutout_bgra, cv2.COLOR_BGRA2RGBA)
        pil = resize_foreground(Image.fromarray(rgba), 0.85)
        arr = np.array(pil).astype(np.float32) / 255.0
        if arr.shape[2] == 4:
            arr = arr[:, :, :3] * arr[:, :, 3:4] + (1 - arr[:, :, 3:4]) * 0.5
        img = Image.fromarray((arr * 255).astype(np.uint8))

        with torch.no_grad():
            scene_codes = self._model([img], device=device)
        size = int(os.environ.get("TRIPOSR_RENDER_SIZE", "320"))
        # 4 orbit views: index 0=0°(front), 1=90°, 2=180°, 3=270°
        views = self._model.render(
            scene_codes, n_views=4, elevation_deg=0.0,
            height=size, width=size, return_type="pil",
        )[0]

        def to_bgr(p):
            return cv2.cvtColor(np.array(p.convert("RGB")), cv2.COLOR_RGB2BGR)

        return {
            "front": _to_dataurl(to_bgr(views[0])),
            "right": _to_dataurl(to_bgr(views[1])),
            "left": _to_dataurl(to_bgr(views[3])),
            "note": "TripoSR 3D mesh rendered at 0°/90°/270° (front/right/left).",
        }

    def build_glb(self, cutout_bgra) -> bytes:
        """Extract a textured 3D mesh from the cutout and return it as GLB bytes."""
        self._ensure_path()
        import torch
        from PIL import Image
        from tsr.utils import resize_foreground

        self._load()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        rgba = cv2.cvtColor(cutout_bgra, cv2.COLOR_BGRA2RGBA)
        pil = resize_foreground(Image.fromarray(rgba), 0.85)
        arr = np.array(pil).astype(np.float32) / 255.0
        if arr.shape[2] == 4:
            arr = arr[:, :, :3] * arr[:, :, 3:4] + (1 - arr[:, :, 3:4]) * 0.5
        img = Image.fromarray((arr * 255).astype(np.uint8))

        with torch.no_grad():
            scene_codes = self._model([img], device=device)
        res = int(os.environ.get("TRIPOSR_MC_RES", "256"))
        meshes = self._model.extract_mesh(scene_codes, True, resolution=res)
        mesh = meshes[0]  # trimesh.Trimesh with vertex colors (raw orientation)
        return mesh.export(file_type="glb")

    def build_turntable(self, cutout_bgra, n_views=24, size=192) -> list:
        """Render a recognizable orbit turntable (list of PNG data URLs).

        Uses TripoSR's neural renderer (upright, correctly-oriented, photo-quality)
        rather than the blobby extracted mesh.
        """
        self._ensure_path()
        import torch
        from PIL import Image
        from tsr.utils import resize_foreground

        self._load()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        rgba = cv2.cvtColor(cutout_bgra, cv2.COLOR_BGRA2RGBA)
        pil = resize_foreground(Image.fromarray(rgba), 0.85)
        arr = np.array(pil).astype(np.float32) / 255.0
        if arr.shape[2] == 4:
            arr = arr[:, :, :3] * arr[:, :, 3:4] + (1 - arr[:, :, 3:4]) * 0.5
        img = Image.fromarray((arr * 255).astype(np.uint8))

        with torch.no_grad():
            scene_codes = self._model([img], device=device)
        views = self._model.render(
            scene_codes, n_views=n_views, elevation_deg=0.0,
            height=size, width=size, return_type="pil",
        )[0]
        return [_to_dataurl(cv2.cvtColor(np.array(v.convert("RGB")), cv2.COLOR_RGB2BGR)) for v in views]


def build_local_glb(img_bgr: np.ndarray, version: str = "realistic") -> bytes:
    """Fully-offline path: photo → person cutout → (version style) → TripoSR → GLB.

    Version type gives different 3D looks offline: realistic (as-is), pixar
    (cartoon), anime (Ghibli) — the cutout is stylized before reconstruction so
    the mesh itself takes on the look.
    """
    cutout = cutout_person(img_bgr).copy()  # rembg returns a read-only array
    style = VERSION_STYLE.get(version)
    if style:
        try:
            from .stylizers import get_stylizer
            sty = get_stylizer(style)
            if sty.available()[0]:
                cutout[:, :, :3] = sty.stylize(cutout[:, :, :3])
        except Exception:
            pass
    return get_builder("triposr").build_glb(cutout)


def build_local_turntable(img_bgr: np.ndarray, version: str = "realistic",
                          n_views: int = None, size: int = None) -> list:
    """Offline recognizable avatar: photo → cutout → (style) → TripoSR turntable."""
    n_views = n_views or int(os.environ.get("TRIPOSR_TT_VIEWS", "18"))
    size = size or int(os.environ.get("TRIPOSR_TT_SIZE", "384"))
    cutout = cutout_person(img_bgr).copy()
    style = VERSION_STYLE.get(version)
    if style:
        try:
            from .stylizers import get_stylizer
            sty = get_stylizer(style)
            if sty.available()[0]:
                cutout[:, :, :3] = sty.stylize(cutout[:, :, :3])
        except Exception:
            pass
    return get_builder("triposr").build_turntable(cutout, n_views=n_views, size=size)


class CloudBuilder(Avatar3DBuilder):
    name = "cloud"
    label = "Cloud API (Replicate)"
    description = "Hosted 3D model — realistic & fast, no local GPU. Uploads your photo."
    supports_profiles = True

    def available(self):
        try:
            import replicate  # noqa: F401
        except Exception:
            return False, "pip install replicate + set REPLICATE_API_TOKEN"
        if not os.environ.get("REPLICATE_API_TOKEN"):
            return False, "set REPLICATE_API_TOKEN (uploads your photo to Replicate)"
        return True, None

    def build(self, cutout_bgra, version="realistic"):
        import io

        import replicate

        model = os.environ.get("REPLICATE_MODEL")
        if not model:
            raise RuntimeError(
                "Set REPLICATE_MODEL to an image→multiview / orbit / 3D model on "
                "Replicate (one that returns several views or a turntable video — "
                "e.g. an SV3D, Zero123++, or TripoSR model). See README."
            )

        # composite on white (most 3D models expect a clean background) and send
        bgr = _on_background(cutout_bgra, bg=(255, 255, 255))
        png = cv2.imencode(".png", bgr)[1].tobytes()

        output = replicate.run(model, input={"image": io.BytesIO(png)})
        return self._normalize(output)

    # ---- output normalization (model-agnostic) ----
    def _normalize(self, output) -> dict:
        sources = _collect_sources(output)
        if not sources:
            raise RuntimeError("Replicate returned no usable image/video output.")

        # a single turntable video -> pull front / left / right frames from it
        first = sources[0]
        if isinstance(first, str) and first.split("?")[0].lower().endswith(
            (".mp4", ".gif", ".webm", ".mov")
        ):
            return _views_from_video(first)

        imgs = [_fetch_image(s) for s in sources]
        imgs = [im for im in imgs if im is not None]
        if not imgs:
            raise RuntimeError("Could not decode Replicate output images.")

        n = len(imgs)
        if n == 1:
            return {
                "front": _to_dataurl(imgs[0]), "left": None, "right": None,
                "note": "Model returned a single view (likely a mesh/GLB or one "
                        "render). Use an orbit/multiview model for side profiles.",
            }
        # assume an orbit starting at the front, going around 360°
        front = imgs[0]
        left = imgs[round(n / 4) % n]
        right = imgs[round(3 * n / 4) % n]
        return {
            "front": _to_dataurl(front),
            "left": _to_dataurl(left),
            "right": _to_dataurl(right),
            "note": f"{n} views returned; mapped orbit → left/front/right.",
        }


class AvatarSDKBuilder(Avatar3DBuilder):
    name = "avatarsdk"
    label = "AvatarSDK (photo → real 3D avatar)"
    description = "Cloud photo-to-3D avatar (glTF/GLB), viewed in an interactive 3D viewer."
    supports_profiles = True  # full 3D model; the viewer rotates it

    BASE = "https://api.avatarsdk.com"

    def available(self):
        if not (os.environ.get("AVATARSDK_CLIENT_ID") and os.environ.get("AVATARSDK_CLIENT_SECRET")):
            return False, "set AVATARSDK_CLIENT_ID/SECRET (Enterprise REST plan; uploads your photo)"
        return True, None

    # -- auth helpers --
    def _token(self):
        import urllib.parse, urllib.request
        data = urllib.parse.urlencode({
            "grant_type": "client_credentials",
            "client_id": os.environ["AVATARSDK_CLIENT_ID"],
            "client_secret": os.environ["AVATARSDK_CLIENT_SECRET"],
        }).encode()
        req = urllib.request.Request(f"{self.BASE}/o/token/", data=data,
            headers={"Content-Type": "application/x-www-form-urlencoded"})
        import json
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.load(r)["access_token"]

    def _player(self, token):
        import json, urllib.request
        req = urllib.request.Request(f"{self.BASE}/players/", data=b"",
            headers={"Authorization": f"Bearer {token}"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.load(r)["code"]

    def build(self, cutout_bgra, version="realistic"):
        import io, json, time, urllib.request, uuid, zipfile

        token = self._token()
        player = self._player(token)
        auth = {"Authorization": f"Bearer {token}", "X-PlayerUID": player}

        # AvatarSDK wants a real photo — send the person on a white background
        photo = cv2.imencode(".png", _on_background(cutout_bgra, bg=(255, 255, 255)))[1].tobytes()

        pipeline = os.environ.get("AVATARSDK_PIPELINE", "metaperson_2.0")
        subtype = os.environ.get("AVATARSDK_SUBTYPE", "male")
        export_params = json.dumps({"format": "glb"})

        # --- multipart create ---
        boundary = "----avatarstudio" + uuid.uuid4().hex
        parts = []
        def field(name, val):
            parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{val}\r\n".encode())
        field("name", "avatar-studio")
        field("pipeline", pipeline)
        field("pipeline_subtype", subtype)
        field("export_parameters", export_params)
        parts.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"photo\"; filename=\"photo.png\"\r\n"
            f"Content-Type: image/png\r\n\r\n".encode() + photo + b"\r\n"
        )
        parts.append(f"--{boundary}--\r\n".encode())
        req = urllib.request.Request(f"{self.BASE}/avatars/", data=b"".join(parts),
            headers={**auth, "Content-Type": f"multipart/form-data; boundary={boundary}"})
        with urllib.request.urlopen(req, timeout=60) as r:
            code = json.load(r)["code"]

        # --- poll ---
        deadline = time.time() + float(os.environ.get("AVATARSDK_TIMEOUT", "300"))
        while time.time() < deadline:
            req = urllib.request.Request(f"{self.BASE}/avatars/{code}/", headers=auth)
            with urllib.request.urlopen(req, timeout=30) as r:
                st = json.load(r)
            if st.get("status") == "Completed":
                break
            if st.get("status") == "Failed":
                raise RuntimeError("AvatarSDK computation failed.")
            time.sleep(5)
        else:
            raise RuntimeError("AvatarSDK timed out.")

        # --- find + download the GLB export ---
        req = urllib.request.Request(f"{self.BASE}/avatars/{code}/exports/", headers=auth)
        with urllib.request.urlopen(req, timeout=30) as r:
            exports = json.load(r)
        glb_bytes = self._download_glb(exports, auth)

        os.makedirs(ASSETS_DIR, exist_ok=True)
        fname = f"avatar_{uuid.uuid4().hex}.glb"
        with open(os.path.join(ASSETS_DIR, fname), "wb") as f:
            f.write(glb_bytes)

        return {
            "model_url": f"/api/asset/{fname}",
            "front": _to_dataurl(_on_background(cutout_bgra, bg=(255, 255, 255))),
            "left": None, "right": None,
            "note": "Real 3D avatar from AvatarSDK — rotate it in the 3D viewer.",
        }

    def _download_glb(self, exports, auth) -> bytes:
        import io, urllib.request, zipfile
        # exports may be a list of {files:[{url}], ...}; grab the first file URL
        items = exports if isinstance(exports, list) else exports.get("results", exports.get("exports", []))
        for exp in items or []:
            for f in exp.get("files", []):
                url = f.get("url") or f.get("file")
                if not url:
                    continue
                req = urllib.request.Request(url, headers=auth)
                with urllib.request.urlopen(req, timeout=120) as r:
                    blob = r.read()
                if url.lower().endswith(".glb"):
                    return blob
                # likely a zip containing the mesh
                try:
                    zf = zipfile.ZipFile(io.BytesIO(blob))
                    for n in zf.namelist():
                        if n.lower().endswith(".glb"):
                            return zf.read(n)
                except Exception:
                    pass
        raise RuntimeError("No GLB found in AvatarSDK exports (check export_parameters/pipeline).")


ASSETS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "outputs")

_ENGINE_CLASSES = [CutoutBuilder, TripoSRBuilder, CloudBuilder, AvatarSDKBuilder]
_INSTANCES: dict[str, Avatar3DBuilder] = {}


def _instance(cls):
    if cls.name not in _INSTANCES:
        _INSTANCES[cls.name] = cls()
    return _INSTANCES[cls.name]


def get_builder(name: str) -> Avatar3DBuilder:
    for cls in _ENGINE_CLASSES:
        if cls.name == name:
            return _instance(cls)
    raise KeyError(f"Unknown engine '{name}'.")


def list_engines() -> list[dict]:
    out = []
    for cls in _ENGINE_CLASSES:
        usable, reason = _instance(cls).available()
        out.append({
            "name": cls.name, "label": cls.label, "description": cls.description,
            "profiles": cls.supports_profiles, "available": usable, "requires": reason,
        })
    return out


def build_avatar(img_bgr: np.ndarray, engine: str, version: str) -> dict:
    builder = get_builder(engine)
    usable, reason = builder.available()
    if not usable:
        raise RuntimeError(f"Engine '{engine}' unavailable: {reason}")

    cutout = cutout_person(img_bgr).copy()  # rembg returns a read-only array

    # Version type changes the LOOK of the avatar. 'realistic' = the plain cutout;
    # stylized versions apply a look to the cutout's pixels (alpha preserved). For
    # the 3D engines this happens BEFORE reconstruction, so the 3D model itself is
    # stylized rather than post-filtered. Applies to every engine, incl. cutout.
    style = VERSION_STYLE.get(version)
    if style and engine != "avatarsdk":  # AvatarSDK needs a real face, not a stylized cutout
        try:
            from .stylizers import get_stylizer
            sty = get_stylizer(style)
            if sty.available()[0]:
                cutout[:, :, :3] = sty.stylize(cutout[:, :, :3])
        except Exception:
            pass

    result = builder.build(cutout, version=version)
    result["engine"] = engine
    result["version"] = version
    result["cutout"] = _to_dataurl(cutout)  # transparent PNG, for reuse
    return result
