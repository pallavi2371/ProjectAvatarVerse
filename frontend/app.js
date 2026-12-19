// Minimal flow: photo + version -> Build my Avatar -> live posed 3D avatar.
const S = { refImage: null, version: null, backendOnline: false };
const $ = (id) => document.getElementById(id);

/* ---- reference photo upload (click + drag & drop) ---- */
(function wireDrop() {
  const drop = $("dropRef"), input = $("refFile"), preview = $("refPreview");
  const open = () => input.click();
  drop.addEventListener("click", (e) => { if (!e.target.closest(".replace-btn")) open(); });
  drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); open(); } });
  input.addEventListener("change", () => set(input.files[0]));
  ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("dragover"); }));
  ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("dragover"); }));
  drop.addEventListener("drop", (e) => set(e.dataTransfer.files[0]));

  function set(file) {
    if (!file) return;
    const name = file.name.toLowerCase();
    const isGlb = name.endsWith(".glb") || file.type === "model/gltf-binary";
    const isFbx = name.endsWith(".fbx");
    if (isGlb || isFbx) {
      // rigged avatar (Mixamo .fbx or Ready Player Me .glb) — load + animate
      const url = URL.createObjectURL(file);
      preview.innerHTML = `<div class="glbchip">🧍 ${file.name}<button type="button" class="replace-btn">Replace</button></div>`;
      preview.hidden = false; drop.classList.add("filled");
      preview.querySelector(".replace-btn").addEventListener("click", (e) => { e.stopPropagation(); open(); });
      $("buildStatus").textContent = "Loaded a rigged avatar — pick a pose (wave/walk) in the viewer.";
      window.AvatarViewer.load(url, { rigged: true, format: isFbx ? "fbx" : "glb" });
      S.refImage = null; refresh();
      return;
    }
    if (!file.type.startsWith("image")) return;
    S.refImage = file;
    const url = URL.createObjectURL(file);
    preview.innerHTML = `<img src="${url}" alt="photo"/><div class="fname"><span>${file.name}</span><button type="button" class="replace-btn">Replace</button></div>`;
    preview.hidden = false; drop.classList.add("filled");
    preview.querySelector(".replace-btn").addEventListener("click", (e) => { e.stopPropagation(); open(); });
    refresh();
  }
})();

/* ---- version types ---- */
async function loadVersions() {
  try {
    const data = await (await fetch("/api/engines")).json();
    S.backendOnline = true;
    $("offlineBanner").hidden = true;
    const sel = $("versionSelect");
    sel.innerHTML = "";
    data.versions.forEach((v) => {
      const o = document.createElement("option");
      o.value = v.name; o.textContent = v.label; sel.appendChild(o);
    });
    S.version = sel.value;
    sel.addEventListener("change", () => { S.version = sel.value; });
  } catch {
    S.backendOnline = false;
    $("offlineBanner").hidden = false;
  }
  refresh();
}

function refresh() {
  $("buildBtn").disabled = !(S.refImage && S.version && S.backendOnline);
}

/* ---- build ---- */
$("buildBtn").addEventListener("click", async () => {
  const btn = $("buildBtn");
  btn.disabled = true;
  $("buildStatus").textContent = "Starting build…";
  try {
    const fd = new FormData();
    fd.append("version", S.version);
    fd.append("reference", S.refImage);
    const res = await fetch("/api/build_avatar", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "failed");
    pollBuild(data.job_id);
  } catch (e) {
    $("buildStatus").textContent = "Error: " + e.message;
    btn.disabled = false;
  }
});

function pollBuild(jobId) {
  const timer = setInterval(async () => {
    let st;
    try { st = await (await fetch(`/api/build_status/${jobId}`)).json(); } catch { return; }
    if (st.status === "running" || st.status === "queued") {
      $("buildStatus").textContent = st.stage || "Building your 3D avatar… (can take a few minutes on CPU)";
    } else if (st.status === "done") {
      clearInterval(timer);
      if (st.frames && st.frames.length) playTurntable(st.frames);
      else if (st.model_url) window.AvatarViewer.load(location.origin + st.model_url, { rigged: st.rigged });
      $("buildStatus").textContent = (st.steps || []).join(" · ");
      $("buildBtn").disabled = false;
    } else if (st.status === "error") {
      clearInterval(timer);
      $("buildStatus").textContent = "Error: " + st.error;
      window.AvatarViewer.demo();
      $("buildBtn").disabled = false;
    }
  }, 1500);
}

// Turntable player: cycles rendered frames (spins), drag to scrub, for the
// offline TripoSR result (recognizable renders, not the blobby mesh).
function playTurntable(frames) {
  const view = $("view3d");
  const canvas = view.querySelector("canvas");
  if (canvas) canvas.style.display = "none";
  $("view3dEmpty").hidden = true;
  let img = $("ttImg");
  if (!img) { img = document.createElement("img"); img.id = "ttImg"; img.className = "tt-image"; view.appendChild(img); }
  img.style.display = "block";
  img.src = frames[0];

  let i = 0, dragging = false, startX = 0, startI = 0;
  clearInterval(window.__ttTimer);
  window.__ttTimer = setInterval(() => {
    if (!dragging) { i = (i + 1) % frames.length; img.src = frames[i]; }
  }, 90);
  img.onpointerdown = (e) => { dragging = true; startX = e.clientX; startI = i; img.setPointerCapture(e.pointerId); };
  img.onpointermove = (e) => {
    if (!dragging) return;
    const d = Math.round((e.clientX - startX) / 8);
    i = ((startI - d) % frames.length + frames.length) % frames.length;
    img.src = frames[i];
  };
  const end = () => { dragging = false; };
  img.onpointerup = end; img.onpointercancel = end;

  const sel = $("poseSelect"); if (sel) sel.innerHTML = "<option>Turntable</option>";
  $("poseStatus").textContent = "Your 3D avatar, rendered from your photo — spinning live. Drag to spin it yourself.";
}

loadVersions();
setInterval(() => { if (!S.backendOnline) loadVersions(); }, 4000);
refresh();
