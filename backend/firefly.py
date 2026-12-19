"""Adobe Firefly API client — text→image generation.

Auth: server-to-server. Exchange FIREFLY_CLIENT_ID / FIREFLY_CLIENT_SECRET at the
Adobe IMS token endpoint for a bearer token, then call the Firefly v3 generate
endpoint. Tokens last ~24h; we cache until shortly before expiry.

Docs: https://developer.adobe.com/firefly-services/docs/firefly-api/
"""
from __future__ import annotations

import json
import os
import time
import urllib.parse
import urllib.request

IMS_TOKEN_URL = "https://ims-na1.adobelogin.com/ims/token/v3"
GENERATE_URL = "https://firefly-api.adobe.io/v3/images/generate"
UPLOAD_URL = "https://firefly-api.adobe.io/v2/storage/image"
SCOPES = "openid,AdobeID,session,additional_info,read_organizations,firefly_api,ff_apis"

# auto-crafted per version type — the user never sees/writes the prompt
AVATAR_PROMPTS = {
    "realistic": "A high quality full-body 3D character render of the person in the "
                 "reference image, standing neutral A-pose, front facing, clean studio "
                 "background, photorealistic CGI 3D avatar",
    "pixar": "A full-body 3D character of the person in the reference image in Pixar / "
             "Disney 3D animated-movie style, standing A-pose, front facing, clean background",
    "anime": "A full-body stylized 3D anime character of the person in the reference "
             "image, standing A-pose, front facing, clean background, cel-shaded 3D",
}

_token = {"value": None, "exp": 0.0}


def available() -> tuple[bool, str | None]:
    if not (os.environ.get("FIREFLY_CLIENT_ID") and os.environ.get("FIREFLY_CLIENT_SECRET")):
        return False, "set FIREFLY_CLIENT_ID and FIREFLY_CLIENT_SECRET"
    return True, None


def _get_token() -> str:
    now = time.time()
    if _token["value"] and _token["exp"] > now + 60:
        return _token["value"]
    cid = os.environ["FIREFLY_CLIENT_ID"]
    secret = os.environ["FIREFLY_CLIENT_SECRET"]
    data = urllib.parse.urlencode({
        "grant_type": "client_credentials",
        "client_id": cid,
        "client_secret": secret,
        "scope": SCOPES,
    }).encode()
    req = urllib.request.Request(
        IMS_TOKEN_URL, data=data,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        resp = json.load(r)
    _token["value"] = resp["access_token"]
    _token["exp"] = now + float(resp.get("expires_in", 86400))
    return _token["value"]


def generate_image(prompt: str, width: int = 1024, height: int = 1024,
                   content_class: str | None = None) -> bytes:
    """Generate one image from a text prompt; return PNG/JPEG bytes."""
    ok, reason = available()
    if not ok:
        raise RuntimeError(f"Firefly unavailable: {reason}")
    token = _get_token()
    cid = os.environ["FIREFLY_CLIENT_ID"]

    body = {
        "prompt": prompt,
        "numVariations": 1,
        "size": {"width": width, "height": height},
    }
    if content_class:  # "photo" or "art"
        body["contentClass"] = content_class

    req = urllib.request.Request(
        GENERATE_URL, data=json.dumps(body).encode(),
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "x-api-key": cid,
            "Authorization": f"Bearer {token}",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            resp = json.load(r)
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "ignore")[:400]
        raise RuntimeError(f"Firefly generate failed ({e.code}): {detail}")

    outputs = resp.get("outputs") or []
    if not outputs:
        raise RuntimeError("Firefly returned no outputs.")
    img_url = outputs[0]["image"]["url"]
    with urllib.request.urlopen(img_url, timeout=120) as r:
        return r.read()


def _upload_reference(image_png: bytes) -> str:
    """Upload a reference image to Firefly storage; return its uploadId."""
    token = _get_token()
    cid = os.environ["FIREFLY_CLIENT_ID"]
    req = urllib.request.Request(
        UPLOAD_URL, data=image_png,
        headers={
            "Content-Type": "image/png",
            "Accept": "application/json",
            "x-api-key": cid,
            "Authorization": f"Bearer {token}",
        },
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        resp = json.load(r)
    # response shape: {"images":[{"id": "..."}]}
    imgs = resp.get("images") or []
    if imgs and imgs[0].get("id"):
        return imgs[0]["id"]
    if resp.get("id"):
        return resp["id"]
    raise RuntimeError("Firefly upload returned no image id.")


def generate_avatar_image(reference_png: bytes, version: str = "realistic",
                          width: int = 1024, height: int = 1024) -> bytes:
    """Turn the user's photo into a 3D-avatar-style image.

    Uses the reference photo as a structure reference so the generated 3D avatar
    resembles the person. Falls back to a text-only generation if the
    reference-upload path isn't available on the account.
    """
    ok, reason = available()
    if not ok:
        raise RuntimeError(f"Firefly unavailable: {reason}")
    prompt = AVATAR_PROMPTS.get(version, AVATAR_PROMPTS["realistic"])
    token = _get_token()
    cid = os.environ["FIREFLY_CLIENT_ID"]

    body = {"prompt": prompt, "numVariations": 1, "size": {"width": width, "height": height}}
    try:
        upload_id = _upload_reference(reference_png)
        body["structure"] = {"imageReference": {"source": {"uploadId": upload_id}}}
    except Exception:
        pass  # fall back to text-only generation

    req = urllib.request.Request(
        GENERATE_URL, data=json.dumps(body).encode(),
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "x-api-key": cid,
            "Authorization": f"Bearer {token}",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            resp = json.load(r)
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "ignore")[:400]
        raise RuntimeError(f"Firefly generate failed ({e.code}): {detail}")
    outputs = resp.get("outputs") or []
    if not outputs:
        raise RuntimeError("Firefly returned no outputs.")
    with urllib.request.urlopen(outputs[0]["image"]["url"], timeout=120) as r:
        return r.read()
