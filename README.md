# Avatar Studio — put your avatar in any video (POC)

A two-step web app:

1. **Create your avatar** — upload one reference photo, **crop the person out**
   (head-to-toe), and build a 3D avatar you can view from **left / front / right**
   via a slider. A **version-type** dropdown (realistic / Pixar-3D / anime-3D) and
   a **3D-engine** dropdown pick how it's built.
2. **Add to a video** — upload a brand ad or any clip, get a lightweight
   read of the video's context (faces / position / brightness), optionally type a
   prompt for tweaks, and put your chosen avatar into the footage.

### 3D engines (all wired — try each)

| Engine | What it does | Status |
|---|---|---|
| `cutout` | Person segmentation (rembg / U2Net) → head-to-toe **front** view | **works now, CPU** |
| `triposr` | TripoSR single-image → 3D mesh, rendered at −90°/0°/+90° (real profiles) | adapter — needs `torch`+`tsr`+weights (GPU recommended) |
| `cloud` | Hosted API (Replicate: TripoSR/SV3D/Zero123) — realistic, no local GPU | adapter — needs `replicate` + `REPLICATE_API_TOKEN` (uploads your photo) |

Honest note: a flat cutout has no side geometry, so **true left/right profiles
require a real 3D engine** (`triposr` or `cloud`). The cutout engine shows the
real front view and clearly marks side profiles as needing a 3D engine — no faked
profiles. The 3D card rotation is a viewing aid; the profile *images* come from
the engine.

## Current UI: one-button flow

The app is a single screen: **reference photo + version type + "Build my Avatar"**
→ a **live 3D avatar** below. It runs as a background job (`/api/build_avatar` →
poll `/api/build_status/{id}`). Behind the button:

1. If a rigged-3D cloud provider (AvatarSDK) + optional Firefly are configured →
   Firefly 3D-avatar image → AvatarSDK **rigged** GLB → the avatar **poses/animates**.
2. **Default, fully offline (the shipped behavior):** photo → person cutout →
   optional per-version stylize (realistic / pixar=cartoon / anime=Ghibli) →
   **TripoSR renders a recognizable orbit turntable** (24 frames, ~1.5–3 min CPU,
   weights from Hugging Face). The viewer plays it as a **spinning avatar** (drag
   to spin). We use TripoSR's neural *render* (clean, upright, looks like the
   person) rather than its extracted mesh (a blobby, white-backed lump). Needs no
   external hosts — works where RPM/AvatarSDK are blocked. Version type changes
   the look. Honest limit: it's a rendered turntable, **not a skeletal-poseable
   rig** — that still requires the (network-gated) cloud avatar services. Tunables:
   `TRIPOSR_*` env vars; frames/size in `build_local_turntable`.

Ready Player Me remains available as a rigged/poseable source where reachable
(`?rpm=<your-subdomain>` + a network that allows readyplayer.me).

### Rigged wave/walk on a network that blocks Ready Player Me

You can still get a **rigged, animatable (wave/walk), high-quality** avatar even
where `readyplayer.me` is blocked at runtime — because it only needs the avatar
*file*, and the animation library is on **jsDelivr (reachable)**:

1. On any reachable device (e.g. your phone), create a free avatar at
   `readyplayer.me` and download its **`.glb`** (or copy the `models.readyplayer.me/<id>.glb` URL and save the file).
2. Back in this app, **drop that `.glb` into the upload box** (it accepts `.glb`
   as well as photos). It loads instantly as a rigged avatar and the viewer
   applies the RPM animation library (Idle / Walk / Run / Dance / Wave), retargeted
   onto its skeleton — all client-side, no blocked hosts at runtime.

This is the recommended path for a genuinely poseable, good-looking avatar; the
offline TripoSR turntable is the no-file fallback (recognizable but soft + not rigged).

### Rigged wave/walk via Mixamo (Adobe — works when Ready Player Me is blocked)

If your network blocks `readyplayer.me` but allows Adobe's **`mixamo.com`** (common
on Adobe corp machines), use Mixamo for rigging + animation — the app accepts
Mixamo **`.fbx`** exports (with the animation embedded):

1. Go to **mixamo.com** (free, Adobe ID). Either pick a character from its library
   or **Upload Character** (a humanoid mesh — e.g. a full-body TripoSR export).
2. Apply an animation (Idle / Walking / Waving / Dancing…).
3. **Download** → format **FBX Binary**, "With Skin".
4. **Drop the `.fbx` into the app** — it loads rigged and plays the animation live
   (three's `FBXLoader`). Drop a different Mixamo `.fbx` to switch the pose.

Everything stays on Adobe + local hosts; no `readyplayer.me`. Note: Mixamo *rigs*
a mesh, it doesn't beautify it — a good likeness of *you* still needs a good input
mesh (RPM, or a rough local TripoSR mesh).

**Ready Player Me needs no server credentials** and is the default working path.
Note: RPM avatars ship *no animation clips*, so the viewer loads the **Ready
Player Me animation library** (GLB, via jsDelivr CORS) — Idle / Walk / Run /
Dance / Wave — and retargets them onto the avatar's matching skeleton.

> Verified here: Build → RPM creator opens; animation packs load (200/CORS);
> the live viewer renders + animates (demo avatar). The actual RPM avatar can't be
> shown in this sandbox because it **blocks the readyplayer.me host** — it loads
> normally in a regular browser (models.readyplayer.me is public + CORS-enabled).

### Live posed avatar (real-time animation)

Step 1 also has a **"Pose your avatar (live 3D)"** viewer (`frontend/viewer3d.js`,
three.js): a rigged avatar animates in real time (`AnimationMixer` + render loop)
and a **Pose / animation** menu switches clips (Idle / Walk / Run / …) live; drag
to orbit. It ships a demo person avatar so it works immediately with no creds.

To pose *your own* likeness, use **Ready Player Me** (free): click "Create your
Ready Player Me avatar" (opens the RPM creator; make one from a selfie) or paste
an existing `models.readyplayer.me/<id>.glb` URL. Note: an avatar can only be
posed if its GLB is **rigged** — TripoSR meshes are static and can't animate.
RPM avatars ship no clips; set `window.RPM_ANIM_URL` to a Mixamo-style animation
GLB (or list of them) and they're retargeted onto the RPM skeleton
(`mixamorig:` bone prefixes are stripped automatically).

### Enabling the 3D engines

**TripoSR (local mesh):**

```bash
pip install torch torchvision                       # CPU works; GPU far faster
git clone https://github.com/VAST-AI-Research/TripoSR third_party/TripoSR
pip install omegaconf einops trimesh transformers huggingface-hub
```

That's all that's needed for the *render* path (left/front/right profiles).
Weights (`stabilityai/TripoSR`, ~1.6 GB) download automatically on first build.
Mesh **export** additionally needs `torchmcubes` (a compiled extension) — not
required for viewing profiles, so we make its import lazy in
`third_party/TripoSR/tsr/models/isosurface.py`. Tunables via env:
`TRIPOSR_PATH`, `TRIPOSR_RENDER_SIZE` (default 320), `TRIPOSR_CHUNK` (default 8192).
On CPU a build takes a few minutes; on a GPU it's seconds.

**Adobe Firefly (generate the base image):**

```bash
export FIREFLY_CLIENT_ID=xxx
export FIREFLY_CLIENT_SECRET=xxx      # Adobe Developer Console → Firefly API creds
```

Step 1 then offers "generate one with Adobe Firefly" — a text prompt produces a
clean base image (`backend/firefly.py`: IMS OAuth → `v3/images/generate`). That
image feeds any 3D engine. **Recommended path:** Firefly → **TripoSR** — a clean,
front-facing, well-lit Firefly portrait reconstructs far better than a random
snapshot, and TripoSR already runs locally (only Firefly creds needed).

**AvatarSDK (photo → real 3D avatar, returns a GLB):**

```bash
export AVATARSDK_CLIENT_ID=xxx
export AVATARSDK_CLIENT_SECRET=xxx    # REST API is Enterprise-plan only
# optional: AVATARSDK_PIPELINE (default metaperson_2.0), AVATARSDK_SUBTYPE (male/female)
```

The `avatarsdk` engine runs the full flow (token → player → create avatar → poll
→ download GLB export). The result is shown in an interactive **`<model-viewer>`**
(true 3D rotation); the left/front/right slider drives the camera orbit. Uploads
your photo to AvatarSDK.

**Cloud API (Replicate):**

```bash
pip install replicate
export REPLICATE_API_TOKEN=r8_xxx            # your token; sends your photo to Replicate
export REPLICATE_MODEL=<owner/model>         # an image→orbit/multiview or 3D model
```

The `cloud` engine sends the cutout to `REPLICATE_MODEL` and normalizes whatever
comes back — a list of orbit images, a turntable video, or a single render — into
front/left/right (see `CloudBuilder._normalize`). Pick a model that returns
multiple views (SV3D / Zero123++ style) for real side profiles; a single-image or
mesh-only model yields just the front. **Privacy:** this uploads your photo to a
third-party service.

This repo is a **proof of concept** with a *pluggable architecture* — both the
"person replacement" model and the avatar "stylizer" are swappable via registries.

```
reference photo ─▶ [ Stylizer ] ─▶ avatar versions ─┐
                                                      ├─▶ [ PersonReplacer ] ─▶ [ prompt ops ] ─▶ output
reference video ─▶ [ context analysis ] ─────────────┘
```

> Legacy note: earlier this was a single-page "Subject Swap" tool. The core
> pipeline is unchanged; the UI is now the two-step **Avatar Studio** wizard.

---

## Model variations to try

There are three broad strategies for "replace the person". They trade off
**fidelity to the reference identity**, **how much of the body/pose changes**,
**compute cost**, and **video temporal stability**. Pick based on what you need.

### 1. Face-only swap (recommended first — cheapest, most robust)

Keep the original body, clothing, pose, and lighting; replace only the **face**
with the reference identity. Best for promos where the body/wardrobe should stay.

| Model / tool | Notes |
|---|---|
| **InsightFace `inswapper_128`** (implemented here) | Fast, single reference image, runs on CPU (slow) or GPU. The de-facto baseline. |
| **ReActor / roop / FaceFusion** | Wrappers around inswapper with better blending, occlusion masks, face restore. |
| **SimSwap** | Higher-res swaps, good identity transfer. |
| **DeepFaceLab / DeepFaceLive** | Train per-identity; best quality but needs many images + training time. |

Post-process with **GFPGAN / CodeFormer** to restore face detail.

**Pros:** cheap, fast, temporally stable frame-to-frame, keeps the promo intact.
**Cons:** only the face changes — body/hair/skin tone of the original remain.

### 2. Full-person: segment + inpaint (medium cost, more control)

Mask the whole person with segmentation, then regenerate that region conditioned
on the reference identity. Changes the whole body, not just the face.

| Component | Options |
|---|---|
| Segmentation / mask | **SAM / SAM 2** (SAM 2 tracks masks across video frames), Mask R-CNN, `rembg` |
| Inpaint / generate | **SDXL Inpainting**, **Flux Fill**, conditioned with **IP-Adapter** or **InstantID** for the reference identity |

**Pros:** can change body, wardrobe, pose region; strong identity via IP-Adapter.
**Cons:** heavier, harder to keep temporally consistent across video frames.

### 3. Identity-conditioned generation (highest fidelity to reference)

Generate the subject from the reference identity directly.

| Model | Notes |
|---|---|
| **InstantID** | Single reference photo → strong identity + pose control (ControlNet). |
| **IP-Adapter / IP-Adapter FaceID** | Reference-image conditioning for SD/SDXL/Flux. |
| **PhotoMaker v2** | Multiple reference photos → consistent subject. |
| **DreamBooth / LoRA** | Fine-tune on the reference person; best consistency, needs training. |

**Video-native (advanced):** for full moving-subject replacement use video diffusion
(**AnimateDiff**, **Stable Video Diffusion**, **Runway/Kling**-style models) driven
by the source video as a pose/motion reference. Highest quality, highest cost.

### Quick guidance

- **"Keep the ad, just change whose face it is"** → Strategy 1 (start here).
- **"Change the whole person / body / outfit"** → Strategy 2.
- **"Generate a new subject with this person's identity"** → Strategy 3.

---

## Avatar workflow (stylize the reference)

A second dropdown turns the reference face into a stylized **avatar** before it's
swapped in. Same pluggable shape as the models — see `backend/stylizers.py`.

| Style | Engine | Status |
|---|---|---|
| Cartoon | OpenCV (bilateral + inked edges) | **works, instant** |
| Pencil sketch | OpenCV `pencilSketch` | **works, instant** |
| Watercolor / painterly | OpenCV `stylization` | **works, instant** |
| **Ghibli** | AnimeGANv2 · Hayao (ONNX) | **works** — auto-downloads ~8 MB once |
| **Anime portrait** | AnimeGANv2 · face-paint (ONNX) | **works** — auto-downloads ~8 MB once |
| Ghibli HQ | SD img2img + LoRA | stub (needs `requirements-heavy.txt`) |

Two important behaviours:

1. **Stylized reference → swap.** The avatar becomes the swap reference. The
   instant OpenCV styles keep facial geometry, so face detection still works;
   very heavy stylization can occasionally break detection.
2. **`Apply this style to the final result too`.** InsightFace always outputs a
   *photoreal* face, so stylizing only the reference will **not** make the video
   look animated. To get a true Ghibli/anime look in the output, enable this
   toggle — the style is then applied to every output frame. (For video this adds
   per-frame cost; instant OpenCV styles stay fast, AnimeGAN is slower.)

The AnimeGAN weights download to `~/.cache/subject-swap/` on first use. Override
with `ANIMEGAN_HAYAO_PATH` / `ANIMEGAN_FACEPAINT_PATH` (local file) or
`ANIMEGAN_HAYAO_URL` / `ANIMEGAN_FACEPAINT_URL` (mirror) if the default Hugging
Face URLs are unreachable.

**API:** `GET /api/models`, `GET /api/styles`, `POST /api/avatars` (all versions
of one photo), `POST /api/stylize` (single avatar preview), `POST /api/analyze`
(video context), and `POST /api/replace` with `style` + `stylize_output` +
`prompt` fields (async job; poll `GET /api/status/{id}`, fetch `GET /api/result/{id}`).

---

## What's implemented in this POC

- A **two-step web UI** (`frontend/`): avatar creator with a version slider +
  pseudo-3D turntable, then a video step with context analysis + optional prompt.
- A **FastAPI backend** (`backend/`) with a job pipeline for images and videos.
- A **model registry** with a common `PersonReplacer` interface (swappable):
  - `insightface` — **working** face swap (Strategy 1).
  - `sam_inpaint` / `instantid` — **adapter/stubs** for Strategies 2 & 3.
- A **stylizer registry** for avatars (cartoon/sketch/watercolor = instant;
  Ghibli/anime = AnimeGANv2 ONNX, auto-download; `sd_ghibli` = stub).
- **Lightweight video context analysis** (`analyze.py`): duration, resolution,
  fps, faces + main-face position, brightness — no GPU/VLM. (Full VLM = extension.)
- **Optional prompt** (`prompt_ops.py`): maps phrases like "black and white",
  "warmer", "make it ghibli" to fast output ops. (Generative edits = diffusion extension.)
- **Video** via frame extract → transform → reassemble (`imageio-ffmpeg`, no
  system ffmpeg needed).
- **Pseudo-3D turntable**: CSS 3D card with auto-sway + drag-to-spin. (True
  single-image→3D reconstruction, e.g. DECA/EG3D, is the documented extension.)

The stubs are real classes that plug into the pipeline — they raise a clear
message telling you which weights/deps to install to enable them.

---

## Run it

```bash
cd /Users/pallavis/project
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # base deps + insightface

# start the API + static frontend
python -m backend.app
# open http://localhost:8000
```

First run of the `insightface` model downloads the `inswapper_128.onnx` and the
`buffalo_l` detector automatically (see `backend/models/face_swap_insightface.py`
for the source). CPU works but is slow; a GPU (CUDA `onnxruntime-gpu`) is much faster.

To enable the diffusion strategies, install the extras noted in each adapter and
in `requirements-heavy.txt`, then select that model in the UI.

---

## Layout

```
project/
├── README.md
├── requirements.txt              # base: fastapi, insightface, imageio, opencv
├── requirements-heavy.txt        # optional: torch, diffusers for strategies 2 & 3
├── backend/
│   ├── app.py                    # FastAPI server + job endpoints
│   ├── pipeline.py               # image/video orchestration
│   ├── video.py                  # frame extract / reassemble
│   ├── stylizers.py              # avatar styles (cartoon / ghibli / anime …)
│   ├── analyze.py                # Step 2 video context analysis
│   ├── prompt_ops.py             # optional-prompt interpreter
│   ├── avatar3d.py               # person cutout + 3D engines (cutout/triposr/cloud)
│   └── models/
│       ├── base.py               # PersonReplacer interface
│       ├── registry.py           # name -> model
│       ├── face_swap_insightface.py
│       ├── sam_inpaint.py        # Strategy 2 adapter (stub)
│       └── instantid.py          # Strategy 3 adapter (stub)
└── frontend/
    ├── index.html
    ├── app.js
    └── style.css
```

## Ethics / consent

Swapping a real person's likeness has legal and ethical implications. Only use
media and reference faces you have the rights and consent to use, and label
synthetic/edited promotional content as required in your jurisdiction.
