import * as THREE from "./vendor/three.module.js";
import { OrbitControls } from "./vendor/OrbitControls.js";

const payload = JSON.parse(document.querySelector("#timelapse-data").textContent);
const archives = payload.archives ?? [];
const frames = archives.flatMap((archive, archiveIndex) =>
  (archive.frames ?? []).map((frame, frameIndex) => ({
    ...frame,
    archive,
    archiveIndex,
    frameIndex,
  })),
);

const canvas = document.querySelector("#sceneCanvas");
const pauseButton = document.querySelector("#pauseButton");
const resetButton = document.querySelector("#resetButton");
const recordButton = document.querySelector("#recordButton");
const checkpointTitle = document.querySelector("#checkpointTitle");
const stepReadout = document.querySelector("#stepReadout");
const seedReadout = document.querySelector("#seedReadout");
const frameReadout = document.querySelector("#frameReadout");
const returnReadout = document.querySelector("#returnReadout");
const positionReadout = document.querySelector("#positionReadout");
const velocityReadout = document.querySelector("#velocityReadout");
const targetReadout = document.querySelector("#targetReadout");
const actionReadout = document.querySelector("#actionReadout");
const errorReadout = document.querySelector("#errorReadout");
const successReadout = document.querySelector("#successReadout");
const timelineFill = document.querySelector("#timelineFill");

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x151719);

const camera = new THREE.PerspectiveCamera(55, 1, 0.05, 200);
camera.position.set(6, 5, 7);

const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.shadowMap.enabled = true;

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.target.set(0, 0.7, 0);

const ambientLight = new THREE.HemisphereLight(0xffffff, 0x25282d, 1.5);
scene.add(ambientLight);

const keyLight = new THREE.DirectionalLight(0xffffff, 2.4);
keyLight.position.set(5, 8, 4);
keyLight.castShadow = true;
scene.add(keyLight);

const fillLight = new THREE.DirectionalLight(0x91b7ff, 0.6);
fillLight.position.set(-5, 3, -4);
scene.add(fillLight);

const grid = new THREE.GridHelper(16, 32, 0x56616c, 0x30363d);
scene.add(grid);

const axes = new THREE.AxesHelper(1.2);
scene.add(axes);

const targetMarker = createTargetMarker();
scene.add(targetMarker);

const rocket = createRocket();
scene.add(rocket.group);

const thrustArrow = new THREE.ArrowHelper(
  new THREE.Vector3(0, 1, 0),
  new THREE.Vector3(),
  1,
  0x4bb4ff,
  0.22,
  0.11,
);
scene.add(thrustArrow);

const targetLine = new THREE.Line(
  new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]),
  new THREE.LineBasicMaterial({ color: 0xf0c15a }),
);
scene.add(targetLine);
const targetLinePositions = targetLine.geometry.attributes.position;

const trailGeometry = new THREE.BufferGeometry();
const trailMaterial = new THREE.LineBasicMaterial({ color: 0x65d58a, transparent: true, opacity: 0.88 });
const trailLine = new THREE.Line(trailGeometry, trailMaterial);
scene.add(trailLine);

const fullTrailGeometry = new THREE.BufferGeometry();
const fullTrailMaterial = new THREE.LineBasicMaterial({ color: 0x9aa3ad, transparent: true, opacity: 0.24 });
const fullTrailLine = new THREE.Line(fullTrailGeometry, fullTrailMaterial);
scene.add(fullTrailLine);

const rotationMatrix = new THREE.Matrix4();
const positionVector = new THREE.Vector3();
const targetVector = new THREE.Vector3();
const forceVector = new THREE.Vector3();
const forceFallback = new THREE.Vector3(0, 1, 0);
const playbackFps = Math.max(1, Number(payload.fps ?? 30));
const frameIntervalMs = 1000 / playbackFps;
let frameCursor = 0;
let lastAdvanceTime = performance.now();
let paused = false;

resize();
window.addEventListener("resize", resize);
pauseButton.addEventListener("click", togglePause);
resetButton.addEventListener("click", resetPlayback);
recordButton.addEventListener("click", recordWebm);
if (frames.length > 0) {
  fitCameraToFrames(frames);
  applyFrame(frames[0]);
}
animate();

function createRocket() {
  const group = new THREE.Group();
  const bodyMaterial = new THREE.MeshStandardMaterial({
    color: 0xd7dde4,
    roughness: 0.48,
    metalness: 0.18,
  });
  const darkMaterial = new THREE.MeshStandardMaterial({ color: 0x343a40, roughness: 0.55 });
  const nozzleMaterial = new THREE.MeshStandardMaterial({
    color: 0xff8a34,
    roughness: 0.36,
    emissive: 0x3a1202,
  });

  const body = new THREE.Mesh(new THREE.CylinderGeometry(0.16, 0.2, 1.15, 32), bodyMaterial);
  body.position.y = 0.1;
  body.castShadow = true;
  group.add(body);

  const nose = new THREE.Mesh(new THREE.ConeGeometry(0.16, 0.34, 32), bodyMaterial);
  nose.position.y = 0.85;
  nose.castShadow = true;
  group.add(nose);

  for (const angle of [0, Math.PI / 2, Math.PI, (3 * Math.PI) / 2]) {
    const fin = new THREE.Mesh(new THREE.BoxGeometry(0.05, 0.22, 0.24), darkMaterial);
    fin.position.set(Math.cos(angle) * 0.18, -0.38, Math.sin(angle) * 0.18);
    fin.rotation.y = -angle;
    fin.castShadow = true;
    group.add(fin);
  }

  const nozzlePivot = new THREE.Group();
  nozzlePivot.position.y = -0.58;
  const nozzle = new THREE.Mesh(new THREE.ConeGeometry(0.12, 0.34, 24), nozzleMaterial);
  nozzle.rotation.x = Math.PI;
  nozzle.position.y = -0.14;
  nozzle.castShadow = true;
  nozzlePivot.add(nozzle);

  const flame = new THREE.Mesh(
    new THREE.ConeGeometry(0.1, 0.55, 24),
    new THREE.MeshBasicMaterial({ color: 0xff9a38, transparent: true, opacity: 0.82 }),
  );
  flame.rotation.x = Math.PI;
  flame.position.y = -0.48;
  nozzlePivot.add(flame);
  group.add(nozzlePivot);

  return { group, nozzlePivot, flame };
}

function createTargetMarker() {
  const group = new THREE.Group();
  const ring = new THREE.Mesh(
    new THREE.TorusGeometry(0.28, 0.018, 8, 42),
    new THREE.MeshBasicMaterial({ color: 0xf0c15a }),
  );
  ring.rotation.x = Math.PI / 2;
  group.add(ring);

  const sphere = new THREE.Mesh(
    new THREE.SphereGeometry(0.08, 24, 12),
    new THREE.MeshStandardMaterial({ color: 0xf0c15a, emissive: 0x332400 }),
  );
  sphere.position.y = 0.08;
  group.add(sphere);
  return group;
}

function animate(now = performance.now()) {
  if (!paused && frames.length > 0 && now - lastAdvanceTime >= frameIntervalMs) {
    const steps = Math.floor((now - lastAdvanceTime) / frameIntervalMs);
    frameCursor = (frameCursor + steps) % frames.length;
    lastAdvanceTime += steps * frameIntervalMs;
    applyFrame(frames[frameCursor]);
  }
  controls.update();
  renderer.render(scene, camera);
  requestAnimationFrame(animate);
}

function applyFrame(frame) {
  simToThree(frame.position, positionVector);
  simToThree(frame.target, targetVector);
  rocket.group.position.copy(positionVector);
  targetMarker.position.copy(targetVector);
  simRotationToThreeMatrix(frame.attitude, rotationMatrix);
  rocket.group.quaternion.setFromRotationMatrix(rotationMatrix);

  const [thrust, alpha, beta] = frame.physicalAction ?? [0, 0, 0];
  rocket.nozzlePivot.rotation.x = alpha;
  rocket.nozzlePivot.rotation.z = -beta;
  rocket.flame.scale.setScalar(Math.max(0.35, Math.min(1.4, thrust / 16)));

  const thrustWorld = thrustVectorWorld(frame.attitude, alpha, beta, thrust);
  simToThree(thrustWorld, forceVector);
  const forceLength = Math.min(2.2, Math.max(0.25, forceVector.length() / 12));
  const forceDirection = forceVector.length() > 1e-6 ? forceVector.normalize() : forceFallback;
  thrustArrow.position.copy(positionVector);
  thrustArrow.setDirection(forceDirection);
  thrustArrow.setLength(forceLength, 0.22, 0.11);

  targetLinePositions.setXYZ(0, positionVector.x, positionVector.y, positionVector.z);
  targetLinePositions.setXYZ(1, targetVector.x, targetVector.y, targetVector.z);
  targetLinePositions.needsUpdate = true;

  updateTrails(frame);
  updateHud(frame);
}

function updateTrails(frame) {
  const archiveFrames = frame.archive.frames ?? [];
  const sampledPositions = archiveFrames.map((item) => simToThree(item.position).toArray());
  fullTrailGeometry.setAttribute("position", new THREE.Float32BufferAttribute(sampledPositions.flat(), 3));

  const start = Math.max(0, frame.frameIndex - Math.max(1, Number(payload.trail ?? 180)));
  const recent = archiveFrames.slice(start, frame.frameIndex + 1).map((item) => simToThree(item.position).toArray());
  trailGeometry.setAttribute("position", new THREE.Float32BufferAttribute(recent.flat(), 3));
}

function updateHud(frame) {
  const archive = frame.archive;
  checkpointTitle.textContent = `Training timelapse ${frame.archiveIndex + 1}/${archives.length}`;
  stepReadout.textContent = `step ${formatInteger(archive.timesteps)}`;
  seedReadout.textContent = `seed ${archive.seed}`;
  frameReadout.textContent = `frame ${frame.index + 1}/${archive.sourceFrames}`;
  returnReadout.textContent = `return ${formatNumber(frame.returnSoFar)} / ${formatNumber(archive.rewardSum)}`;
  positionReadout.textContent = `pos ${formatVector(frame.position)}`;
  velocityReadout.textContent = `vel ${formatVector(frame.velocity)}`;
  targetReadout.textContent = `target ${formatVector(frame.target)}`;
  actionReadout.textContent = `action ${formatVector(frame.physicalAction)}`;
  const errors = frame.errors ?? {};
  errorReadout.textContent = `err p ${formatNumber(errors.position)} v ${formatNumber(errors.velocity)} a ${formatNumber(errors.attitude)}`;
  successReadout.textContent = `success ${Boolean(errors.success)}`;
  timelineFill.style.width = `${((frameCursor + 1) / Math.max(1, frames.length)) * 100}%`;
}

function fitCameraToFrames(allFrames) {
  const box = new THREE.Box3();
  for (const frame of allFrames) {
    box.expandByPoint(simToThree(frame.position));
    box.expandByPoint(simToThree(frame.target));
  }
  if (box.isEmpty()) return;
  const center = box.getCenter(new THREE.Vector3());
  const size = box.getSize(new THREE.Vector3());
  const radius = Math.max(2.5, size.length() * 0.75);
  controls.target.copy(center);
  camera.position.copy(center).add(new THREE.Vector3(radius, radius * 0.78, radius * 1.05));
  camera.near = 0.05;
  camera.far = Math.max(50, radius * 10);
  camera.updateProjectionMatrix();
}

function togglePause() {
  paused = !paused;
  pauseButton.textContent = paused ? "继续" : "暂停";
  lastAdvanceTime = performance.now();
}

function resetPlayback() {
  frameCursor = 0;
  lastAdvanceTime = performance.now();
  if (frames.length > 0) applyFrame(frames[0]);
}

async function recordWebm() {
  if (!window.MediaRecorder || !canvas.captureStream || frames.length === 0) return;
  const previousPaused = paused;
  paused = true;
  pauseButton.textContent = "继续";
  recordButton.disabled = true;
  recordButton.textContent = "录制中";

  const stream = canvas.captureStream(playbackFps);
  const mimeType = preferredMimeType();
  const recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);
  const chunks = [];
  recorder.addEventListener("dataavailable", (event) => {
    if (event.data.size > 0) chunks.push(event.data);
  });
  recorder.start();

  for (let index = 0; index < frames.length; index += 1) {
    frameCursor = index;
    applyFrame(frames[index]);
    controls.update();
    renderer.render(scene, camera);
    await sleep(frameIntervalMs);
  }

  await new Promise((resolve) => {
    recorder.addEventListener("stop", resolve, { once: true });
    recorder.stop();
  });
  const blob = new Blob(chunks, { type: recorder.mimeType || "video/webm" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = "training_timelapse.webm";
  link.click();
  URL.revokeObjectURL(url);

  paused = previousPaused;
  pauseButton.textContent = paused ? "继续" : "暂停";
  lastAdvanceTime = performance.now();
  recordButton.disabled = false;
  recordButton.textContent = "录制 WebM";
}

function resize() {
  const width = Math.max(1, window.innerWidth);
  const height = Math.max(1, window.innerHeight);
  camera.aspect = width / height;
  camera.updateProjectionMatrix();
  renderer.setSize(width, height, false);
}

function simToThree(v, output = new THREE.Vector3()) {
  return output.set(v[0], v[2], v[1]);
}

function simRotationToThreeMatrix(q, matrix = new THREE.Matrix4()) {
  const [qw, qx, qy, qz] = q;
  const r = [
    [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qw * qz), 2 * (qx * qz + qw * qy)],
    [2 * (qx * qy + qw * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qw * qx)],
    [2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), 1 - 2 * (qx * qx + qy * qy)],
  ];
  const p = [
    [1, 0, 0],
    [0, 0, 1],
    [0, 1, 0],
  ];
  const m = multiply3(multiply3(p, r), transpose3(p));
  matrix.set(
    m[0][0], m[0][1], m[0][2], 0,
    m[1][0], m[1][1], m[1][2], 0,
    m[2][0], m[2][1], m[2][2], 0,
    0, 0, 0, 1,
  );
  return matrix;
}

function thrustVectorWorld(q, alpha, beta, thrust) {
  const directionBody = [
    Math.sin(beta),
    -Math.sin(alpha),
    Math.cos(alpha) * Math.cos(beta),
  ];
  const norm = Math.hypot(...directionBody) || 1;
  const unit = directionBody.map((value) => value / norm);
  const [qw, qx, qy, qz] = q;
  const r = [
    [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qw * qz), 2 * (qx * qz + qw * qy)],
    [2 * (qx * qy + qw * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qw * qx)],
    [2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), 1 - 2 * (qx * qx + qy * qy)],
  ];
  return [
    thrust * dot(r[0], unit),
    thrust * dot(r[1], unit),
    thrust * dot(r[2], unit),
  ];
}

function multiply3(a, b) {
  return a.map((row) => b[0].map((_, column) => row.reduce((sum, value, i) => sum + value * b[i][column], 0)));
}

function transpose3(a) {
  return a[0].map((_, column) => a.map((row) => row[column]));
}

function dot(a, b) {
  return a.reduce((sum, value, index) => sum + value * b[index], 0);
}

function formatVector(values) {
  return values.map((value) => Number(value).toFixed(2)).join(", ");
}

function formatNumber(value) {
  return Number(value ?? 0).toFixed(2);
}

function formatInteger(value) {
  return Number(value ?? 0).toLocaleString("en-US");
}

function preferredMimeType() {
  for (const type of ["video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm"]) {
    if (MediaRecorder.isTypeSupported(type)) return type;
  }
  return "";
}

function sleep(ms) {
  return new Promise((resolve) => window.setTimeout(resolve, ms));
}
