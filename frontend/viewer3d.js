// Real-time animated 3D avatar viewer (three.js).
// - Loads a rigged GLB, plays its animation clips via an AnimationMixer.
// - Pose/animation menu switches clips live (real-time render loop).
// - Ready Player Me: create/load a rigged avatar from a photo, animate it with a
//   compatible clip pack (Mixamo-style names are remapped to RPM's skeleton).
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { FBXLoader } from "three/addons/loaders/FBXLoader.js";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

// A rigged PERSON with embedded Idle/Walk/Run clips — instant, CORS-friendly demo.
const DEMO_AVATAR = "https://threejs.org/examples/models/gltf/Soldier.glb";
// Ready Player Me animation library (GLB, CORS via jsDelivr). RPM avatars ship no
// clips, so we load these and retarget onto the avatar's (matching) skeleton.
const RPM_ANIM_BASE = "https://cdn.jsdelivr.net/gh/readyplayerme/animation-library@master/masculine/glb/";
const ANIM_PACKS = [
  { name: "Idle", url: RPM_ANIM_BASE + "idle/M_Standing_Idle_001.glb" },
  { name: "Walk", url: RPM_ANIM_BASE + "locomotion/M_Walk_001.glb" },
  { name: "Run", url: RPM_ANIM_BASE + "locomotion/M_Run_001.glb" },
  { name: "Dance", url: RPM_ANIM_BASE + "dance/M_Dances_001.glb" },
  { name: "Wave", url: RPM_ANIM_BASE + "expression/M_Standing_Expressions_001.glb" },
];
const el = (id) => document.getElementById(id);

let renderer, scene, camera, controls, clock, mixer;
let root = null, actions = {}, active = null;

function init() {
  const view = el("view3d");
  if (!view) return;
  renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(window.devicePixelRatio);
  renderer.setSize(view.clientWidth, view.clientHeight);
  renderer.shadowMap.enabled = true;
  view.appendChild(renderer.domElement);

  scene = new THREE.Scene();
  camera = new THREE.PerspectiveCamera(45, view.clientWidth / view.clientHeight, 0.1, 100);
  camera.position.set(0, 1.4, 4);

  scene.add(new THREE.HemisphereLight(0xbcd0ff, 0x33384a, 1.1));
  scene.add(new THREE.AmbientLight(0xffffff, 0.9));   // guarantees color shows even w/ bad normals
  const key = new THREE.DirectionalLight(0xffffff, 2.0);
  key.position.set(2, 5, 3); key.castShadow = true; scene.add(key);
  const fill = new THREE.DirectionalLight(0xffffff, 1.0);
  fill.position.set(-2, 2, 2); scene.add(fill);

  const ground = new THREE.Mesh(
    new THREE.CircleGeometry(6, 48),
    new THREE.MeshStandardMaterial({ color: 0x14161d, roughness: 1 })
  );
  ground.rotation.x = -Math.PI / 2; ground.receiveShadow = true; scene.add(ground);

  controls = new OrbitControls(camera, renderer.domElement);
  controls.target.set(0, 1, 0);
  controls.enablePan = false; controls.minDistance = 1.5; controls.maxDistance = 8;
  controls.autoRotate = false; controls.autoRotateSpeed = 3.5;
  controls.update();

  clock = new THREE.Clock();
  window.addEventListener("resize", onResize);
  animate();
}

function onResize() {
  const view = el("view3d");
  if (!view || !renderer) return;
  camera.aspect = view.clientWidth / view.clientHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(view.clientWidth, view.clientHeight);
}

function animate() {
  requestAnimationFrame(animate);
  if (mixer) mixer.update(clock.getDelta());
  controls && controls.update();
  renderer && renderer.render(scene, camera);
}

// Skinned meshes report their BIND-POSE geometry box (often lying down); use the
// actual bone world positions when available, else the object box.
function computeBox(obj) {
  obj.updateMatrixWorld(true);
  const box = new THREE.Box3();
  const v = new THREE.Vector3();
  let bones = 0;
  obj.traverse((o) => {
    if (o.isSkinnedMesh && o.skeleton) {
      o.skeleton.bones.forEach((b) => box.expandByPoint(b.getWorldPosition(v.clone())));
      bones += o.skeleton.bones.length;
    }
  });
  if (bones === 0) box.setFromObject(obj);
  return box;
}

function frameModel(obj) {
  // 1) center horizontally + stand on the ground (feet at y=0) so nothing is
  //    occluded by the ground plane
  let box = computeBox(obj);
  const c = box.getCenter(new THREE.Vector3());
  obj.position.x -= c.x;
  obj.position.z -= c.z;
  obj.position.y -= box.min.y;

  // 2) fit the whole model in view via its bounding sphere
  box = computeBox(obj);
  const sphere = box.getBoundingSphere(new THREE.Sphere());
  const r = Math.max(sphere.radius, 0.001);
  const fov = camera.fov * Math.PI / 180;
  const dist = (r / Math.sin(fov / 2)) * 1.08;

  controls.target.copy(sphere.center);
  camera.position.set(sphere.center.x, sphere.center.y, sphere.center.z + dist);
  camera.near = dist / 100;
  camera.far = dist * 100;
  camera.updateProjectionMatrix();
  controls.minDistance = dist * 0.3;
  controls.maxDistance = dist * 4;
  controls.update();
}

// strip Mixamo's "mixamorig:" / "mixamorig" prefix so clips retarget onto RPM bones
function retarget(clip) {
  clip.tracks.forEach((t) => { t.name = t.name.replace(/mixamorig[:_]?/i, ""); });
  return clip;
}

function setClips(clips) {
  actions = {}; active = null;
  const sel = el("poseSelect");
  sel.innerHTML = "";
  if (!clips.length) {
    sel.innerHTML = "<option>(no animations)</option>";
    el("poseStatus").textContent =
      "Avatar loaded (live 3D). No animation clips embedded — set window.RPM_ANIM_URL to a Mixamo-style pack to enable poses.";
    return;
  }
  clips.forEach((c) => {
    actions[c.name] = mixer.clipAction(c);
    const o = document.createElement("option");
    o.value = c.name; o.textContent = c.name; sel.appendChild(o);
  });
  play(clips[0].name);
  el("poseStatus").textContent = "Playing live. Pick a pose; drag to orbit.";
}

function play(name) {
  const next = actions[name];
  if (!next) return;
  if (active && active !== next) {
    next.reset().play();
    active.crossFadeTo(next, 0.3, false);
  } else {
    next.reset().play();
  }
  active = next;
}

async function loadAvatar(url, opts = {}) {
  el("poseStatus").textContent = "Loading avatar…";
  if (el("view3dEmpty")) el("view3dEmpty").hidden = true;
  // if we were showing a turntable image, restore the 3D canvas
  const ttImg = el("ttImg"); if (ttImg) ttImg.style.display = "none";
  const cnv = el("view3d").querySelector("canvas"); if (cnv) cnv.style.display = "block";

  const isFbx = opts.format === "fbx" || url.toLowerCase().split("?")[0].endsWith(".fbx");
  try {
    let obj, clips;
    if (isFbx) {                                   // Mixamo export (rig + animation)
      obj = await new FBXLoader().loadAsync(url);
      clips = obj.animations || [];
    } else {
      const gltf = await new GLTFLoader().loadAsync(url);
      obj = gltf.scene; clips = gltf.animations || [];
    }
    if (root) scene.remove(root);
    root = obj;
    root.traverse((o) => {
      if (!o.isMesh) return;
      o.castShadow = true;
      if (o.geometry && !o.geometry.attributes.normal) o.geometry.computeVertexNormals();
      const mats = Array.isArray(o.material) ? o.material : [o.material];
      mats.forEach((m) => {
        if (!m) return;
        if (o.geometry?.attributes?.color) { m.vertexColors = true; if (m.color) m.color.setRGB(1, 1, 1); }
        if ("metalness" in m) m.metalness = 0;
        if ("roughness" in m) m.roughness = 1;
        m.side = THREE.DoubleSide;   // TripoSR meshes can have inconsistent winding
        m.needsUpdate = true;
      });
    });
    scene.add(root);
    frameModel(root);
    mixer = new THREE.AnimationMixer(root);

    // Static, unrigged mesh (e.g. TripoSR): can't skeletal-pose — auto-rotate it
    // so it's a live, interactive 3D view (drag to look around).
    if (opts.rigged === false && !clips.length) {
      controls.autoRotate = true;
      controls.autoRotateSpeed = 3.5;
      const sel = el("poseSelect");
      sel.innerHTML = "<option>Auto-rotate</option>";
      el("poseStatus").textContent = "Your 3D avatar — spinning live. Drag to look around, scroll to zoom.";
      return;
    }

    controls.autoRotate = false;
    // Rigged but no clips (Ready Player Me GLB): load the RPM animation library
    if (!clips.length) {
      el("poseStatus").textContent = "Loading animation poses…";
      const gl = new GLTFLoader();
      for (const pack of ANIM_PACKS) {
        try {
          const g = await gl.loadAsync(pack.url);
          const clip = (g.animations || [])[0];
          if (clip) { clip.name = pack.name; clips.push(retarget(clip)); }
        } catch (e) { /* skip a pack that fails */ }
      }
    }
    setClips(clips);
  } catch (e) {
    el("poseStatus").textContent = "Couldn't load that avatar (" + e.message + ") — showing the demo.";
    if (url !== DEMO_AVATAR) loadAvatar(DEMO_AVATAR);   // never leave the viewer blank
  }
}

/* ---- Ready Player Me creator ---- */
// The shared "demo" subdomain may not resolve; use your own free subdomain via
// ?rpm=<subdomain> in the URL, or localStorage.setItem('rpmSubdomain','<sub>').
function rpmSubdomain() {
  return new URLSearchParams(location.search).get("rpm")
    || localStorage.getItem("rpmSubdomain") || "demo";
}
function openRPM() {
  const modal = el("rpmModal"), frame = el("rpmFrame");
  if (!modal) return;
  frame.src = `https://${rpmSubdomain()}.readyplayer.me/avatar?frameApi&bodyType=fullbody`;
  modal.hidden = false;
}
function closeRPM() {
  const modal = el("rpmModal");
  if (modal) { modal.hidden = true; el("rpmFrame").src = "about:blank"; }
}
window.addEventListener("message", (ev) => {
  let data = ev.data;
  try { if (typeof data === "string") data = JSON.parse(data); } catch { return; }
  if (data?.source !== "readyplayerme") return;
  if (data.eventName === "v1.frame.ready") {
    el("rpmFrame").contentWindow.postMessage(
      JSON.stringify({ target: "readyplayerme", type: "subscribe", eventName: "v1.**" }), "*");
  }
  if (data.eventName === "v1.avatar.exported") {
    closeRPM();
    loadAvatar(data.data.url);   // https://models.readyplayer.me/<id>.glb
  }
});

/* ---- public API (called by app.js after "Build my Avatar") ---- */
window.AvatarViewer = {
  load: (url, opts) => loadAvatar(url, opts),
  demo: () => loadAvatar(DEMO_AVATAR),
  openRPM,
};

/* ---- wire up ---- */
function boot() {
  if (!el("view3d")) return;
  init();
  el("poseSelect").addEventListener("change", (e) => play(e.target.value));
  const c = el("rpmClose");
  if (c) c.addEventListener("click", closeRPM);
  loadAvatar(DEMO_AVATAR);   // show a live posed avatar immediately
}

if (document.readyState === "loading")
  document.addEventListener("DOMContentLoaded", boot);
else boot();
