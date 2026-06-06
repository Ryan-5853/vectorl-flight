import * as THREE from "three";
import { OrbitControls } from "/vendor/OrbitControls.js";

const canvas = document.querySelector("#sceneCanvas");
const controllerSelect = document.querySelector("#controllerSelect");
const pauseButton = document.querySelector("#pauseButton");
const resetButton = document.querySelector("#resetButton");
const targetResetButton = document.querySelector("#targetResetButton");
const substepsInput = document.querySelector("#substepsInput");
const targetZInput = document.querySelector("#targetZInput");
const stepReadout = document.querySelector("#stepReadout");
const rewardReadout = document.querySelector("#rewardReadout");
const targetReadout = document.querySelector("#targetReadout");
const positionReadout = document.querySelector("#positionReadout");
const velocityReadout = document.querySelector("#velocityReadout");
const actionReadout = document.querySelector("#actionReadout");
const fpsReadout = document.querySelector("#fpsReadout");
const frameReadout = document.querySelector("#frameReadout");
const renderReadout = document.querySelector("#renderReadout");
const stateApplyReadout = document.querySelector("#stateApplyReadout");
const totalLatencyReadout = document.querySelector("#totalLatencyReadout");
const httpReadout = document.querySelector("#httpReadout");
const backendReadout = document.querySelector("#backendReadout");
const controllerLatencyReadout = document.querySelector("#controllerLatencyReadout");
const physicsLatencyReadout = document.querySelector("#physicsLatencyReadout");
const simLagReadout = document.querySelector("#simLagReadout");
const substepsReadout = document.querySelector("#substepsReadout");
const chartSourceReadout = document.querySelector("#chartSourceReadout");
const chartPositionReadout = document.querySelector("#chartPositionReadout");
const chartVelocityReadout = document.querySelector("#chartVelocityReadout");
const chartAttitudeReadout = document.querySelector("#chartAttitudeReadout");
const chartAngularRateReadout = document.querySelector("#chartAngularRateReadout");
const observationCharts = [
  {
    key: "position",
    canvas: document.querySelector("#positionChart"),
    readout: chartPositionReadout,
    labels: ["x", "y", "z"],
    colors: ["#4bb4ff", "#f0c15a", "#72d47e"],
    values: [],
  },
  {
    key: "velocity",
    canvas: document.querySelector("#velocityChart"),
    readout: chartVelocityReadout,
    labels: ["vx", "vy", "vz"],
    colors: ["#4bb4ff", "#f0c15a", "#72d47e"],
    values: [],
  },
  {
    key: "attitude",
    canvas: document.querySelector("#attitudeChart"),
    readout: chartAttitudeReadout,
    labels: ["qw", "qx", "qy", "qz"],
    colors: ["#edf1f5", "#4bb4ff", "#f0c15a", "#ff8a34"],
    values: [],
  },
  {
    key: "angular_velocity",
    canvas: document.querySelector("#angularRateChart"),
    readout: chartAngularRateReadout,
    labels: ["wx", "wy", "wz"],
    colors: ["#4bb4ff", "#f0c15a", "#72d47e"],
    values: [],
  },
];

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

const raycaster = new THREE.Raycaster();
const pointer = new THREE.Vector2();
const dragPlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0);
const positionVector = new THREE.Vector3();
const targetVector = new THREE.Vector3();
const forceVector = new THREE.Vector3();
const forceFallback = new THREE.Vector3(0, 1, 0);
const targetLinePositions = targetLine.geometry.attributes.position;
const rocketRotationMatrix = new THREE.Matrix4();
const performanceMetrics = {
  fps: 0,
  frameMs: 0,
  renderMs: 0,
  stateApplyMs: 0,
  totalMs: 0,
  httpMs: 0,
};
const visualState = {
  startTime: performance.now(),
  durationMs: 33,
  startPosition: new THREE.Vector3(),
  endPosition: new THREE.Vector3(),
  renderPosition: new THREE.Vector3(),
  startTarget: new THREE.Vector3(),
  endTarget: new THREE.Vector3(),
  renderTarget: new THREE.Vector3(),
  startForce: new THREE.Vector3(),
  endForce: new THREE.Vector3(),
  renderForce: new THREE.Vector3(),
  startQuaternion: new THREE.Quaternion(),
  endQuaternion: new THREE.Quaternion(),
  renderQuaternion: new THREE.Quaternion(),
  startAction: { thrust: 0, alpha: 0, beta: 0 },
  endAction: { thrust: 0, alpha: 0, beta: 0 },
  renderAction: { thrust: 0, alpha: 0, beta: 0 },
};
let draggingTarget = false;
let paused = false;
let latestState = null;
let target = [0, 0, 0];
let activeTarget = [0, 0, 0];
const controllerNumericIds = new Map();
const controllerObservationSources = new Map();
let requestInFlight = false;
let lastFrameTime = performance.now();
let lastStateReceiveTime = 0;
let simStepMs = 20;
let simAccumulatorMs = 0;
const maxChartSamples = 240;

init();

async function init() {
  resize();
  window.addEventListener("resize", resize);
  renderer.domElement.addEventListener("pointerdown", onPointerDown);
  renderer.domElement.addEventListener("pointermove", onPointerMove);
  window.addEventListener("pointerup", onPointerUp);
  pauseButton.addEventListener("click", togglePause);
  resetButton.addEventListener("click", resetSimulation);
  targetResetButton.addEventListener("click", resetTarget);
  controllerSelect.addEventListener("change", () => postStep(1));
  targetZInput.addEventListener("input", onTargetHeightInput);

  const initial = await fetchJson("/api/state");
  simStepMs = Math.max(1, Number(initial.dt || 0.02) * 1000);
  populateControllers(initial.controllers, initial.controller);
  applyState(initial);
  animate();
}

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

async function postStep(substeps) {
  if (substeps <= 0) return;
  requestInFlight = true;
  const requestStarted = performance.now();
  try {
    const state = await fetchBinaryStep(substeps);
    performanceMetrics.httpMs = performance.now() - requestStarted;
    applyState(state);
  } finally {
    requestInFlight = false;
  }
}

async function resetSimulation() {
  const state = await fetchJson("/api/reset", {
    method: "POST",
    body: JSON.stringify({
      controller: controllerSelect.value,
      target,
      seed: 42,
    }),
  });
  applyState(state);
}

async function resetTarget() {
  setRequestedTarget([0, 0, 0]);
  await postStep(1);
}

function applyState(state) {
  const applyStarted = performance.now();
  const receiveTime = performance.now();
  latestState = state;
  if (state.controllers && controllerSelect.options.length === 0) {
    populateControllers(state.controllers, state.controller);
  }
  simStepMs = Math.max(1, Number(state.dt || 0.02) * 1000);
  activeTarget = state.target;
  if (state.requested_target) {
    target = state.requested_target;
  }
  targetZInput.value = Number(target[2]).toFixed(2);
  queueVisualState(state, receiveTime);

  stepReadout.textContent = `step ${state.step_count}`;
  rewardReadout.textContent = `reward ${formatNumber(state.reward)}`;
  targetReadout.textContent = `target ${formatVector(target)}`;
  positionReadout.textContent = formatVector(state.observation.position);
  velocityReadout.textContent = formatVector(state.observation.velocity);
  actionReadout.textContent = formatVector(state.action.values);
  updateObservationCharts(state);
  performanceMetrics.stateApplyMs = performance.now() - applyStarted;
  performanceMetrics.totalMs = performanceMetrics.httpMs + performanceMetrics.stateApplyMs;
  updatePerformanceReadouts(state.performance);
}

function queueVisualState(state, receiveTime) {
  renderVisual(receiveTime);
  visualState.startPosition.copy(visualState.renderPosition);
  visualState.startTarget.copy(visualState.renderTarget);
  visualState.startForce.copy(visualState.renderForce);
  visualState.startQuaternion.copy(visualState.renderQuaternion);
  visualState.startAction.thrust = visualState.renderAction.thrust;
  visualState.startAction.alpha = visualState.renderAction.alpha;
  visualState.startAction.beta = visualState.renderAction.beta;

  simToThree(state.observation.position, visualState.endPosition);
  simToThree(target, visualState.endTarget);
  simToThree(state.action.thrust_vector_world, visualState.endForce);
  simRotationToThreeMatrix(state.observation.attitude, rocketRotationMatrix);
  visualState.endQuaternion.setFromRotationMatrix(rocketRotationMatrix);
  visualState.endAction.thrust = state.action.thrust;
  visualState.endAction.alpha = state.action.alpha;
  visualState.endAction.beta = state.action.beta;

  const observedInterval = lastStateReceiveTime > 0 ? receiveTime - lastStateReceiveTime : 33;
  const simulatedInterval = Math.max(
    simStepMs,
    Number(state.performance?.substeps || 1) * simStepMs,
  );
  visualState.durationMs = Math.max(
    8,
    Math.min(120, Math.max(observedInterval * 0.5, simulatedInterval)),
  );
  visualState.startTime = receiveTime;
  lastStateReceiveTime = receiveTime;
}

function populateControllers(controllers, selected) {
  controllerSelect.innerHTML = "";
  controllerNumericIds.clear();
  controllerObservationSources.clear();
  for (const controller of controllers) {
    controllerNumericIds.set(controller.id, Number(controller.numeric_id ?? controllerNumericIds.size));
    controllerObservationSources.set(
      controller.id,
      String(controller.observation_source || "measured"),
    );
    const option = document.createElement("option");
    option.value = controller.id;
    option.textContent = controller.label;
    option.selected = controller.id === selected;
    controllerSelect.appendChild(option);
  }
}

async function fetchBinaryStep(substeps) {
  const controllerId = controllerNumericIds.get(controllerSelect.value) ?? 0;
  const payload = new Float32Array([
    controllerId,
    target[0],
    target[1],
    target[2],
    substeps,
  ]);
  const response = await fetch("/api/step.bin", {
    method: "POST",
    headers: { "Content-Type": "application/octet-stream" },
    body: payload.buffer,
  });
  if (!response.ok) throw new Error(await response.text());
  const buffer = await response.arrayBuffer();
  return parseBinaryState(new Float32Array(buffer));
}

function parseBinaryState(data) {
  if (data.length !== 31 && data.length !== 44) {
    throw new Error(`Expected 31 or 44 float32 state values, got ${data.length}`);
  }
  const flags = data[29];
  const chartObservation =
    data.length >= 44
      ? {
          source: controllerObservationSources.get(controllerSelect.value) || "controller",
          position: copySlice(data, 31, 34),
          velocity: copySlice(data, 34, 37),
          attitude: copySlice(data, 37, 41),
          angular_velocity: copySlice(data, 41, 44),
        }
      : null;
  return {
    controller: controllerSelect.value,
    target: copySlice(data, 13, 16),
    requested_target: target.slice(),
    dt: data[23],
    step_count: data[28],
    reward: data[22],
    terminated: Boolean(flags & 1),
    truncated: Boolean(flags & 2),
    observation: {
      position: copySlice(data, 0, 3),
      velocity: copySlice(data, 3, 6),
      attitude: copySlice(data, 6, 10),
      angular_velocity: copySlice(data, 10, 13),
    },
    chart_observation: chartObservation,
    action: {
      values: copySlice(data, 16, 19),
      thrust: data[16],
      alpha: data[17],
      beta: data[18],
      thrust_vector_world: copySlice(data, 19, 22),
    },
    performance: {
      substeps: data[30],
      controller_ms_per_step: data[24],
      physics_ms_per_step: data[25],
      backend_total_ms: data[26],
      backend_overhead_ms: data[27],
    },
  };
}

function onPointerDown(event) {
  updatePointer(event);
  raycaster.setFromCamera(pointer, camera);
  const hits = raycaster.intersectObject(targetMarker, true);
  if (hits.length === 0) return;
  draggingTarget = true;
  dragPlane.constant = -target[2];
  controls.enabled = false;
  renderer.domElement.setPointerCapture(event.pointerId);
}

function onPointerMove(event) {
  if (!draggingTarget) return;
  updatePointer(event);
  raycaster.setFromCamera(pointer, camera);
  const point = new THREE.Vector3();
  if (!raycaster.ray.intersectPlane(dragPlane, point)) return;
  setRequestedTarget(threeToSim(point));
}

async function onPointerUp(event) {
  if (!draggingTarget) return;
  draggingTarget = false;
  controls.enabled = true;
  renderer.domElement.releasePointerCapture?.(event.pointerId);
  await postStep(1);
}

async function onTargetHeightInput() {
  const z = Number(targetZInput.value);
  if (!Number.isFinite(z)) return;
  setRequestedTarget([target[0], target[1], z]);
  await postStep(1);
}

function setRequestedTarget(nextTarget) {
  target = nextTarget.map(Number);
  const point = simToThree(target);
  targetMarker.position.copy(point);
  visualState.startTarget.copy(point);
  visualState.endTarget.copy(point);
  visualState.renderTarget.copy(point);
  targetZInput.value = Number(target[2]).toFixed(2);
  targetReadout.textContent = `target ${formatVector(target)}`;
}

function updatePointer(event) {
  const rect = renderer.domElement.getBoundingClientRect();
  pointer.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
  pointer.y = -(((event.clientY - rect.top) / rect.height) * 2 - 1);
}

function togglePause() {
  paused = !paused;
  pauseButton.textContent = paused ? "继续" : "暂停";
}

function animate() {
  const frameStarted = performance.now();
  const frameDelta = frameStarted - lastFrameTime;
  lastFrameTime = frameStarted;
  performanceMetrics.frameMs = smooth(performanceMetrics.frameMs, frameDelta);
  performanceMetrics.fps = performanceMetrics.frameMs > 0 ? 1000 / performanceMetrics.frameMs : 0;
  driveRealtimeSimulation(frameDelta);
  controls.update();
  renderVisual(frameStarted);
  const renderStarted = performance.now();
  renderer.render(scene, camera);
  performanceMetrics.renderMs = smooth(performanceMetrics.renderMs, performance.now() - renderStarted);
  updateFrontendPerformanceReadouts();
  requestAnimationFrame(animate);
}

function driveRealtimeSimulation(frameDelta) {
  if (paused || draggingTarget) {
    simAccumulatorMs = 0;
    return;
  }
  simAccumulatorMs = Math.min(250, simAccumulatorMs + Math.min(frameDelta, 100));
  if (requestInFlight || simAccumulatorMs < simStepMs) return;

  const maxCatchupSubsteps = Math.max(1, Math.min(10, Number(substepsInput.value || 4)));
  const substeps = Math.min(maxCatchupSubsteps, Math.floor(simAccumulatorMs / simStepMs));
  simAccumulatorMs -= substeps * simStepMs;
  void postStep(substeps);
}

function renderVisual(now) {
  const t = Math.max(
    0,
    Math.min(1, (now - visualState.startTime) / Math.max(1, visualState.durationMs)),
  );
  visualState.renderPosition.lerpVectors(
    visualState.startPosition,
    visualState.endPosition,
    t,
  );
  visualState.renderTarget.lerpVectors(
    visualState.startTarget,
    visualState.endTarget,
    t,
  );
  visualState.renderForce.lerpVectors(visualState.startForce, visualState.endForce, t);
  visualState.renderQuaternion.slerpQuaternions(
    visualState.startQuaternion,
    visualState.endQuaternion,
    t,
  );

  rocket.group.position.copy(visualState.renderPosition);
  rocket.group.quaternion.copy(visualState.renderQuaternion);
  targetMarker.position.copy(visualState.renderTarget);

  targetLinePositions.setXYZ(
    0,
    visualState.renderPosition.x,
    visualState.renderPosition.y,
    visualState.renderPosition.z,
  );
  targetLinePositions.setXYZ(
    1,
    visualState.renderTarget.x,
    visualState.renderTarget.y,
    visualState.renderTarget.z,
  );
  targetLinePositions.needsUpdate = true;

  const forceLength = Math.min(2.2, Math.max(0.25, visualState.renderForce.length() / 12));
  const forceDirection =
    visualState.renderForce.length() > 1e-6
      ? forceVector.copy(visualState.renderForce).normalize()
      : forceFallback;
  thrustArrow.position.copy(visualState.renderPosition);
  thrustArrow.setDirection(forceDirection);
  thrustArrow.setLength(forceLength, 0.22, 0.11);

  const alpha = lerp(visualState.startAction.alpha, visualState.endAction.alpha, t);
  const beta = lerp(visualState.startAction.beta, visualState.endAction.beta, t);
  const thrust = lerp(visualState.startAction.thrust, visualState.endAction.thrust, t);
  visualState.renderAction.alpha = alpha;
  visualState.renderAction.beta = beta;
  visualState.renderAction.thrust = thrust;
  rocket.nozzlePivot.rotation.x = alpha;
  rocket.nozzlePivot.rotation.z = -beta;
  rocket.flame.scale.setScalar(Math.max(0.35, Math.min(1.4, thrust / 16)));
}

function resize() {
  const rect = canvas.parentElement.getBoundingClientRect();
  camera.aspect = rect.width / Math.max(1, rect.height);
  camera.updateProjectionMatrix();
  renderer.setSize(rect.width, rect.height, false);
  renderObservationCharts();
}

async function fetchJson(url, options = {}) {
  const response = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!response.ok) throw new Error(await response.text());
  return response.json();
}

function simToThree(v, output = new THREE.Vector3()) {
  return output.set(v[0], v[2], v[1]);
}

function threeToSim(v) {
  return [v.x, v.z, v.y];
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

function updatePerformanceReadouts(backend = {}) {
  backendReadout.textContent = formatMs(backend.backend_total_ms);
  controllerLatencyReadout.textContent = `${formatMs(backend.controller_ms_per_step)} / step`;
  physicsLatencyReadout.textContent = `${formatMs(backend.physics_ms_per_step)} / step`;
  simLagReadout.textContent = formatMs(simAccumulatorMs);
  substepsReadout.textContent = String(backend.substeps ?? 0);
  updateFrontendPerformanceReadouts();
}

function updateFrontendPerformanceReadouts() {
  fpsReadout.textContent = performanceMetrics.fps.toFixed(1);
  frameReadout.textContent = formatMs(performanceMetrics.frameMs);
  renderReadout.textContent = formatMs(performanceMetrics.renderMs);
  stateApplyReadout.textContent = formatMs(performanceMetrics.stateApplyMs);
  totalLatencyReadout.textContent = formatMs(performanceMetrics.totalMs);
  httpReadout.textContent = formatMs(performanceMetrics.httpMs);
  simLagReadout.textContent = formatMs(simAccumulatorMs);
}

function updateObservationCharts(state) {
  const observation = state.chart_observation || state.measured_observation || state.observation;
  const source = state.chart_observation?.source || "measured";
  chartSourceReadout.textContent = formatObservationSource(source);
  for (const chart of observationCharts) {
    const values = observation?.[chart.key] || [];
    if (values.length === 0) continue;
    chart.values.push(values.map(Number));
    if (chart.values.length > maxChartSamples) {
      chart.values.splice(0, chart.values.length - maxChartSamples);
    }
    chart.readout.textContent = formatVector(values);
  }
  renderObservationCharts();
}

function renderObservationCharts() {
  for (const chart of observationCharts) {
    renderObservationChart(chart);
  }
}

function renderObservationChart(chart) {
  const canvas = chart.canvas;
  if (!canvas) return;
  const rect = canvas.getBoundingClientRect();
  const pixelRatio = Math.min(window.devicePixelRatio || 1, 2);
  const width = Math.max(1, Math.floor(rect.width * pixelRatio));
  const height = Math.max(1, Math.floor(rect.height * pixelRatio));
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, width, height);
  drawChartGrid(ctx, width, height, pixelRatio);

  if (chart.values.length < 2) return;
  const dimensions = chart.values[chart.values.length - 1].length;
  const allValues = chart.values.flat();
  let min = Math.min(...allValues);
  let max = Math.max(...allValues);
  if (!Number.isFinite(min) || !Number.isFinite(max)) return;
  if (Math.abs(max - min) < 1e-6) {
    min -= 1;
    max += 1;
  } else {
    const pad = (max - min) * 0.12;
    min -= pad;
    max += pad;
  }

  for (let dimension = 0; dimension < dimensions; dimension += 1) {
    drawSeries(
      ctx,
      chart.values,
      dimension,
      chart.colors[dimension % chart.colors.length],
      min,
      max,
      width,
      height,
      pixelRatio,
    );
  }
  drawChartScale(ctx, min, max, width, height, pixelRatio);
}

function drawChartGrid(ctx, width, height, pixelRatio) {
  ctx.save();
  ctx.strokeStyle = "rgb(255 255 255 / 8%)";
  ctx.lineWidth = pixelRatio;
  for (let i = 1; i < 4; i += 1) {
    const y = (height * i) / 4;
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(width, y);
    ctx.stroke();
  }
  ctx.restore();
}

function drawSeries(ctx, values, dimension, color, min, max, width, height, pixelRatio) {
  const xScale = width / Math.max(1, maxChartSamples - 1);
  const yScale = height / (max - min);
  const startIndex = Math.max(0, values.length - maxChartSamples);
  ctx.save();
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.6 * pixelRatio;
  ctx.beginPath();
  for (let i = startIndex; i < values.length; i += 1) {
    const x = (i - startIndex) * xScale;
    const y = height - (values[i][dimension] - min) * yScale;
    if (i === startIndex) {
      ctx.moveTo(x, y);
    } else {
      ctx.lineTo(x, y);
    }
  }
  ctx.stroke();
  ctx.restore();
}

function drawChartScale(ctx, min, max, width, height, pixelRatio) {
  ctx.save();
  ctx.fillStyle = "rgb(174 184 194 / 92%)";
  ctx.font = `${11 * pixelRatio}px ui-sans-serif, system-ui, sans-serif`;
  ctx.textAlign = "right";
  ctx.textBaseline = "top";
  ctx.fillText(formatCompact(max), width - 5 * pixelRatio, 4 * pixelRatio);
  ctx.textBaseline = "bottom";
  ctx.fillText(formatCompact(min), width - 5 * pixelRatio, height - 4 * pixelRatio);
  ctx.restore();
}

function smooth(previous, current) {
  return previous === 0 ? current : previous * 0.9 + current * 0.1;
}

function lerp(a, b, t) {
  return a + (b - a) * t;
}

function multiply3(a, b) {
  return a.map((row) => b[0].map((_, column) => row.reduce((sum, value, i) => sum + value * b[i][column], 0)));
}

function transpose3(a) {
  return a[0].map((_, column) => a.map((row) => row[column]));
}

function formatVector(values) {
  return values.map((value) => Number(value).toFixed(2)).join(", ");
}

function formatNumber(value) {
  return Number(value).toFixed(3);
}

function formatMs(value) {
  return `${Number(value ?? 0).toFixed(2)} ms`;
}

function formatCompact(value) {
  const number = Number(value);
  if (Math.abs(number) >= 100) return number.toFixed(0);
  if (Math.abs(number) >= 10) return number.toFixed(1);
  return number.toFixed(2);
}

function formatObservationSource(source) {
  if (source === "controller_differentiated") return "differentiated observer";
  if (source === "controller") return "controller observation";
  return "measured observation";
}

function copySlice(data, start, stop) {
  return Array.from(data.subarray(start, stop), Number);
}
