import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const WS_URL = window.NEUROSCORPION_WS_URL || "ws://127.0.0.1:8081/ws/telemetry";
const PROXY_HTTP = WS_URL.replace(/^ws/, "http").replace(/\/ws\/telemetry$/, "");

const REGIONS = [
  { id: "R1_LEXICAL",      y: -6, color: 0x38bdf8, hex: "#38bdf8" },
  { id: "R2_COMMON_SENSE", y: -2, color: 0x34d399, hex: "#34d399" },
  { id: "R3_LOGIC_BANKS",  y:  2, color: 0xf59e0b, hex: "#f59e0b" },
  { id: "R4_SYNTHESIS",    y:  6, color: 0xa855f7, hex: "#a855f7" },
];

const viewport = document.getElementById("viewport");
const connPill = document.getElementById("conn-pill");
const armPill = document.getElementById("arm-pill");
const vramPill = document.getElementById("vram-pill");
const tpsPill = document.getElementById("tps-pill");
const frameMeta = document.getElementById("frame-meta");
const regionBars = document.getElementById("region-bars");
const moeRouterBox = document.getElementById("moe-router-box");
const nodeInspector = document.getElementById("node-inspector");
const tokenPreview = document.getElementById("token-preview");
const scrubber = document.getElementById("scrubber");
const stepLabel = document.getElementById("step-label");
const stepMax = document.getElementById("step-max");
const liveBtn = document.getElementById("live-btn");
const armBtn = document.getElementById("arm-btn");
const resetBtn = document.getElementById("reset-btn");
const interventionBox = document.getElementById("intervention-controls");

// Intervention state mirrored with /dev/shm/neuroscorpion_control
const ctrlState = {
  enabled: false,
  regions: Object.fromEntries(REGIONS.map((r) => [r.id, { gain: 1.0, clamp: 0.0, bias: 0.0 }])),
};

function renderInterventionControls() {
  armBtn.textContent = ctrlState.enabled ? "ARMED (CLICK TO BYPASS)" : "ARM INTERVENTIONS";
  armBtn.classList.toggle("armed", ctrlState.enabled);
  armPill.textContent = ctrlState.enabled ? "ARMED" : "BYPASS";
  armPill.classList.toggle("armed", ctrlState.enabled);

  interventionBox.innerHTML = "";
  for (const reg of REGIONS) {
    const r = ctrlState.regions[reg.id];
    const div = document.createElement("div");
    div.className = "ctrl-block";
    div.innerHTML = `
      <div class="region-row">
        <span style="color:${reg.hex}">${reg.id}</span>
        <span id="lbl-${reg.id}">Gain ${r.gain.toFixed(2)}x · Clamp ${r.clamp > 0 ? r.clamp.toFixed(1) : "OFF"}</span>
      </div>
      <input class="ctrl-slider" type="range" min="0.0" max="2.0" step="0.05" value="${r.gain}" data-reg="${reg.id}" data-prop="gain" />
      <input class="ctrl-slider" type="range" min="0.0" max="15.0" step="0.5" value="${r.clamp}" data-reg="${reg.id}" data-prop="clamp" />
    `;
    interventionBox.appendChild(div);
  }

  interventionBox.querySelectorAll("input").forEach((el) => {
    el.addEventListener("input", () => {
      const regId = el.dataset.reg;
      const prop = el.dataset.prop;
      ctrlState.regions[regId][prop] = parseFloat(el.value);
      const r = ctrlState.regions[regId];
      document.getElementById(`lbl-${regId}`).textContent =
        `Gain ${r.gain.toFixed(2)}x · Clamp ${r.clamp > 0 ? r.clamp.toFixed(1) : "OFF"}`;
      pushControlState();
    });
  });
}

async function pushControlState() {
  try {
    await fetch(`${PROXY_HTTP}/control/interventions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(ctrlState),
    });
  } catch (_) {}
}

armBtn.addEventListener("click", () => {
  ctrlState.enabled = !ctrlState.enabled;
  renderInterventionControls();
  pushControlState();
});

resetBtn.addEventListener("click", async () => {
  ctrlState.enabled = false;
  for (const reg of REGIONS) {
    ctrlState.regions[reg.id] = { gain: 1.0, clamp: 0.0, bias: 0.0 };
  }
  renderInterventionControls();
  try {
    await fetch(`${PROXY_HTTP}/control/reset`, { method: "POST" });
  } catch (_) {}
});

renderInterventionControls();

// Three.js scene setup
const scene = new THREE.Scene();
scene.fog = new THREE.FogExp2(0x060911, 0.025);

const camera = new THREE.PerspectiveCamera(50, viewport.clientWidth / viewport.clientHeight, 0.1, 200);
camera.position.set(14, 10, 18);

const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
renderer.setPixelRatio(window.devicePixelRatio);
renderer.setSize(viewport.clientWidth, viewport.clientHeight);
viewport.appendChild(renderer.domElement);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.06;

scene.add(new THREE.AmbientLight(0xffffff, 0.55));
const keyLight = new THREE.PointLight(0x38bdf8, 2.0, 60);
keyLight.position.set(12, 16, 12);
scene.add(keyLight);

const grid = new THREE.GridHelper(22, 22, 0x1e293b, 0x0f172a);
grid.position.y = -8;
scene.add(grid);

const nodeMeshes = [];
const nodeGeo = new THREE.SphereGeometry(0.45, 20, 20);
const lineMat = new THREE.LineBasicMaterial({ color: 0x1e293b, transparent: true, opacity: 0.45 });

for (const reg of REGIONS) {
  for (let x = 0; x < 4; x++) {
    for (let z = 0; z < 3; z++) {
      const mat = new THREE.MeshStandardMaterial({
        color: reg.color,
        emissive: reg.color,
        emissiveIntensity: 0.25,
        roughness: 0.35,
        metalness: 0.2,
      });
      const mesh = new THREE.Mesh(nodeGeo, mat);
      mesh.position.set((x - 1.5) * 3.0, reg.y, (z - 1.0) * 3.0);
      mesh.userData = { regionId: reg.id, bank: x, cluster: z, hex: reg.hex };
      scene.add(mesh);
      nodeMeshes.push(mesh);
    }
  }
}

for (let r = 0; r < REGIONS.length - 1; r++) {
  for (let x = 0; x < 4; x++) {
    for (let z = 0; z < 3; z++) {
      const pts = [
        new THREE.Vector3((x - 1.5) * 3.0, REGIONS[r].y, (z - 1.0) * 3.0),
        new THREE.Vector3((x - 1.5) * 3.0, REGIONS[r + 1].y, (z - 1.0) * 3.0),
      ];
      scene.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), lineMat));
    }
  }
}

const raycaster = new THREE.Raycaster();
const pointer = new THREE.Vector2();
let activeFrame = null;

renderer.domElement.addEventListener("pointerdown", (ev) => {
  const rect = renderer.domElement.getBoundingClientRect();
  pointer.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
  pointer.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
  raycaster.setFromCamera(pointer, camera);
  const hits = raycaster.intersectObjects(nodeMeshes);
  if (hits.length > 0) {
    const meta = hits[0].object.userData;
    const rInfo = activeFrame?.regions?.[meta.regionId] || {};
    nodeInspector.innerHTML = `
      <div style="color:${meta.hex};font-weight:bold;">${meta.regionId}</div>
      <div>Logic Bank X: ${meta.bank} · Cluster Z: ${meta.cluster}</div>
      <div>Layers: ${rInfo.layer_range ? rInfo.layer_range.join("–") : "--"}</div>
      <div>Energy: ${rInfo.energy ?? "--"} · Target: ${rInfo.target_quant ?? "--"}</div>
      <div>Active Experts: ${(rInfo.active_experts || []).join(", ") || "dense / none"}</div>
    `;
  }
});

const history = [];
let followLive = true;

liveBtn.addEventListener("click", () => {
  followLive = !followLive;
  liveBtn.classList.toggle("active", followLive);
  if (followLive && history.length > 0) {
    scrubber.value = history.length - 1;
    applyFrame(history[history.length - 1], history.length - 1);
  }
});

scrubber.addEventListener("input", () => {
  followLive = false;
  liveBtn.classList.remove("active");
  const idx = parseInt(scrubber.value, 10);
  if (history[idx]) applyFrame(history[idx], idx);
});

function applyFrame(frame, idx) {
  activeFrame = frame;
  stepLabel.textContent = String(idx + 1);
  vramPill.textContent = `VRAM: ${Math.round(frame.vram_used_mb || 0)}/${Math.round(frame.vram_total_mb || 0)} MiB`;
  tpsPill.textContent = `TPS: ${(frame.tokens_per_sec || 0).toFixed(1)}`;
  frameMeta.innerHTML = `
    Step: <strong>${frame.step}</strong> · Tap: <strong>${frame.source}</strong><br/>
    Token: <code>${(frame.token || "(idle)").replace(/</g, "&lt;")}</code><br/>
    Entropy: <strong>${(frame.entropy || 0).toFixed(2)} bits</strong> · Top-1 P: <strong>${(frame.top_prob || 1).toFixed(2)}</strong>
  `;

  const regs = frame.regions || {};
  let barsHtml = "";
  for (const reg of REGIONS) {
    const info = regs[reg.id] || {};
    const energy = Math.max(0, Math.min(1, Number(info.energy || 0)));
    barsHtml += `
      <div class="region-row">
        <span style="color:${reg.hex}">${reg.id}</span>
        <span>${energy.toFixed(2)}</span>
      </div>
      <div class="bar-bg"><div class="bar-fill" style="width:${(energy * 100).toFixed(1)}%;background:${reg.hex}"></div></div>
    `;
  }
  regionBars.innerHTML = barsHtml;

  let moeLines = [];
  for (const reg of REGIONS) {
    const exps = (regs[reg.id]?.active_experts || []).slice(0, 8);
    if (exps.length > 0) {
      const chips = exps
        .map((e) => `<span style="display:inline-block;padding:1px 5px;margin:1px 3px 1px 0;border-radius:3px;background:#1e293b;color:${reg.hex};">E${e}</span>`)
        .join("");
      moeLines.push(`<div><span style="color:${reg.hex}">${reg.id.slice(0, 2)}</span> ${chips}</div>`);
    }
  }
  if (moeRouterBox) {
    moeRouterBox.innerHTML = moeLines.length > 0
      ? moeLines.join("")
      : "Dense model (no routed experts active)";
  }

  for (const mesh of nodeMeshes) {
    const info = regs[mesh.userData.regionId] || {};
    const energy = Math.max(0.05, Math.min(1.0, Number(info.energy || 0.1)));
    const exps = info.active_experts || [];
    const bankHit = exps.some((e) => (e % 4) === mesh.userData.bank);
    const boost = bankHit ? 1.35 : 1.0;
    const phase = 1.0 + 0.15 * Math.sin(frame.step * 0.4 + mesh.userData.bank + mesh.userData.cluster);
    mesh.scale.setScalar((0.7 + energy * 1.1) * phase * boost);
    mesh.material.emissiveIntensity = (0.2 + energy * 1.4) * (bankHit ? 1.6 : 1.0);
  }
}

function connectWS() {
  const ws = new WebSocket(WS_URL);
  ws.onopen = () => {
    connPill.textContent = "LIVE";
    connPill.classList.add("live");
  };
  ws.onmessage = (ev) => {
    const frame = JSON.parse(ev.data);
    if (frame.token) {
      history.push(frame);
      if (history.length > 2048) history.shift();
      scrubber.max = String(history.length - 1);
      stepMax.textContent = String(history.length);
      tokenPreview.textContent += frame.token;
      tokenPreview.scrollTop = tokenPreview.scrollHeight;
      if (followLive) {
        scrubber.value = String(history.length - 1);
        applyFrame(frame, history.length - 1);
      }
    } else if (followLive && history.length === 0) {
      applyFrame(frame, 0);
    }
  };
  ws.onclose = () => {
    connPill.textContent = "RECONNECTING";
    connPill.classList.remove("live");
    setTimeout(connectWS, 1500);
  };
}

connectWS();

window.addEventListener("resize", () => {
  camera.aspect = viewport.clientWidth / viewport.clientHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(viewport.clientWidth, viewport.clientHeight);
});

function animate() {
  requestAnimationFrame(animate);
  controls.update();
  renderer.render(scene, camera);
}
animate();


// Directional Manifold Steering (/control/steering)
const steerMeta = document.getElementById("steer-meta");
const steerBtn = document.getElementById("steer-btn");
const steerAlphaSlider = document.getElementById("steer-alpha");
const steerAlphaLbl = document.getElementById("steer-alpha-lbl");

let steerState = { enabled: false, alpha: 1.0, n_layers: 0, n_embd: 0, profile_path: null };

function renderSteeringUI() {
  steerBtn.textContent = steerState.enabled ? "STEERING ACTIVE (DISABLE)" : "ENABLE STEERING";
  steerBtn.classList.toggle("armed", steerState.enabled);
  steerAlphaSlider.value = String(steerState.alpha ?? 1.0);
  steerAlphaLbl.textContent = Number(steerState.alpha ?? 1.0).toFixed(2);
  if (steerState.n_layers > 0) {
    const name = (steerState.profile_path || "loaded").split("/").pop();
    steerMeta.textContent = `${name} (${steerState.n_layers}L × ${steerState.n_embd}D)`;
  } else {
    steerMeta.textContent = "No .npz profile loaded (run: neuroscorpion steer --profile ...)";
  }
}

async function pollSteeringState() {
  try {
    const res = await fetch(`${PROXY_HTTP}/control/steering`);
    if (res.ok) {
      steerState = await res.json();
      renderSteeringUI();
    }
  } catch (_) {}
}

async function pushSteeringState() {
  try {
    const res = await fetch(`${PROXY_HTTP}/control/steering`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ enabled: steerState.enabled, alpha: steerState.alpha }),
    });
    if (res.ok) {
      steerState = await res.json();
      renderSteeringUI();
    }
  } catch (_) {}
}

steerBtn.addEventListener("click", () => {
  steerState.enabled = !steerState.enabled;
  renderSteeringUI();
  pushSteeringState();
});

steerAlphaSlider.addEventListener("input", () => {
  steerState.alpha = parseFloat(steerAlphaSlider.value);
  steerAlphaLbl.textContent = steerState.alpha.toFixed(2);
  pushSteeringState();
});

pollSteeringState();
setInterval(pollSteeringState, 4000);
