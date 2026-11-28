// ==========================================================================
// Persistent 2D LiDAR SLAM — Studio Web Console Client
// ==========================================================================

const canvas = document.getElementById("slam-canvas");
const ctx = canvas.getContext("2d");
const container = document.getElementById("canvas-container");

// UI Elements - Header Telemetry
const statusBadge = document.getElementById("status-badge");
const statusText = document.getElementById("status-text");
const poseX = document.getElementById("pose-x");
const poseY = document.getElementById("pose-y");
const poseYaw = document.getElementById("pose-yaw");
const confBar = document.getElementById("confidence-bar");
const confVal = document.getElementById("confidence-val");
const areaVal = document.getElementById("area-val");
const submapsVal = document.getElementById("submaps-val");
const keyframesVal = document.getElementById("keyframes-val");
const distanceVal = document.getElementById("distance-val");
const fpsVal = document.getElementById("fps-val");

// Diagnostics
const diagConn = document.getElementById("diag-conn");
const diagPtsCount = document.getElementById("diag-pts-count");
const diagResidual = document.getElementById("diag-residual");
const diagDegen = document.getElementById("diag-degen");
const diagActiveSubmap = document.getElementById("diag-active-submap");
const diagTravel = document.getElementById("diag-travel");
const diagArea = document.getElementById("diag-area");
const cursorCoord = document.getElementById("cursor-coord");

// Compass HUD & Scale Ruler
const compassNeedle = document.getElementById("compass-needle");
const compassDeg = document.getElementById("compass-deg");
const scaleRulerBar = document.getElementById("scale-ruler-bar");
const scaleRulerLabel = document.getElementById("scale-ruler-label");

// Form Inputs & Toolbar Buttons
const mapNameInput = document.getElementById("map-name-input");
const btnFollow = document.getElementById("btn-follow");
const btnFitMap = document.getElementById("btn-fit-map");
const btnZoomIn = document.getElementById("btn-zoom-in");
const btnZoomOut = document.getElementById("btn-zoom-out");
const btnResetView = document.getElementById("btn-reset-view");

const btnToggleGrid = document.getElementById("btn-toggle-grid");
const btnToggleRings = document.getElementById("btn-toggle-rings");
const btnToggleFan = document.getElementById("btn-toggle-fan");
const btnTogglePts = document.getElementById("btn-toggle-pts");
const btnToggleTrail = document.getElementById("btn-toggle-trail");
const btnToggleFloor = document.getElementById("btn-toggle-floor");

const btnDirCCW = document.getElementById("btn-dir-ccw");
const btnDirCW = document.getElementById("btn-dir-cw");
const offsetButtons = document.querySelectorAll(".btn-offset");

// --------------------------------------------------------------------------
// Viewport & Rendering State
// --------------------------------------------------------------------------
let scale = 45.0; // pixels per meter
let panX = 0;
let panY = 0;
let isDragging = false;
let startX = 0, startY = 0;
let followRobot = true;

// Layer Visibility Toggles
const layers = {
  grid: true,
  rings: true,
  fan: true,
  points: true,
  trail: true,
  floor: true,
};

// SLAM Telemetry State
let currentPose = [0.0, 0.0, 0.0]; // [x, y, theta]
let trajectory = [];
let livePts = [];
let submapsList = [];
const submapImages = {}; // id -> HTMLImageElement
let lastFrameTime = performance.now();
let frameCount = 0;
let currentFps = 0;

// Hardware Calibration State
let currentInverted = true;
let currentAngleOffset = 0.0;

// --------------------------------------------------------------------------
// High-DPI Canvas Setup & Resize
// --------------------------------------------------------------------------
function resizeCanvas() {
  const dpr = window.devicePixelRatio || 1;
  const rect = container.getBoundingClientRect();
  canvas.width = Math.round(rect.width * dpr);
  canvas.height = Math.round(rect.height * dpr);
  canvas.style.width = `${rect.width}px`;
  canvas.style.height = `${rect.height}px`;

  ctx.setTransform(1, 0, 0, 1, 0, 0); // reset transform
  ctx.scale(dpr, dpr);

  if (panX === 0 && panY === 0) {
    panX = rect.width / 2;
    panY = rect.height / 2;
  }
  updateScaleRuler();
  render();
}
window.addEventListener("resize", resizeCanvas);
setTimeout(resizeCanvas, 50);

// World to Screen transformation (World +X is right, World +Y is up)
function worldToScreen(wx, wy) {
  return [panX + wx * scale, panY - wy * scale];
}

function screenToWorld(sx, sy) {
  return [(sx - panX) / scale, (panY - sy) / scale];
}

// --------------------------------------------------------------------------
// Pan & Zoom Controls
// --------------------------------------------------------------------------
canvas.addEventListener("mousedown", (e) => {
  if (e.button === 0) {
    isDragging = true;
    startX = e.clientX - panX;
    startY = e.clientY - panY;
    if (followRobot) {
      setFollowMode(false);
    }
  }
});

window.addEventListener("mouseup", () => {
  isDragging = false;
});

canvas.addEventListener("mousemove", (e) => {
  const rect = canvas.getBoundingClientRect();
  const mouseX = e.clientX - rect.left;
  const mouseY = e.clientY - rect.top;

  if (isDragging) {
    panX = e.clientX - startX;
    panY = e.clientY - startY;
    render();
  }

  const [wx, wy] = screenToWorld(mouseX, mouseY);
  cursorCoord.textContent = `X: ${wx >= 0 ? "+" : ""}${wx.toFixed(2)}m | Y: ${wy >= 0 ? "+" : ""}${wy.toFixed(2)}m`;
});

canvas.addEventListener("wheel", (e) => {
  e.preventDefault();
  const zoomFactor = e.deltaY < 0 ? 1.15 : 0.87;
  const rect = canvas.getBoundingClientRect();
  const mouseX = e.clientX - rect.left;
  const mouseY = e.clientY - rect.top;

  panX = mouseX - (mouseX - panX) * zoomFactor;
  panY = mouseY - (mouseY - panY) * zoomFactor;
  scale = Math.min(Math.max(scale * zoomFactor, 8.0), 350.0);
  updateScaleRuler();
  render();
}, { passive: false });

function setFollowMode(val) {
  followRobot = val;
  btnFollow.classList.toggle("active", followRobot);
  if (followRobot) {
    centerOnRobot();
  }
}

btnFollow.addEventListener("click", () => {
  setFollowMode(!followRobot);
});

function centerOnRobot() {
  const rect = container.getBoundingClientRect();
  panX = rect.width / 2 - currentPose[0] * scale;
  panY = rect.height / 2 + currentPose[1] * scale;
  render();
}

btnResetView.addEventListener("click", () => {
  const rect = container.getBoundingClientRect();
  panX = rect.width / 2;
  panY = rect.height / 2;
  scale = 45.0;
  setFollowMode(false);
  updateScaleRuler();
  render();
  showToast("View reset to origin", "info");
});

btnZoomIn.addEventListener("click", () => {
  scale = Math.min(scale * 1.25, 350.0);
  updateScaleRuler();
  render();
});

btnZoomOut.addEventListener("click", () => {
  scale = Math.max(scale * 0.8, 8.0);
  updateScaleRuler();
  render();
});

btnFitMap.addEventListener("click", () => {
  fitMapBounds();
});

function fitMapBounds() {
  if (!submapsList || submapsList.length === 0) {
    btnResetView.click();
    return;
  }

  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;

  for (const sm of submapsList) {
    if (sm.origin_x !== undefined && sm.width_m !== undefined) {
      minX = Math.min(minX, sm.origin_x);
      maxX = Math.max(maxX, sm.origin_x + sm.width_m);
      minY = Math.min(minY, sm.origin_y);
      maxY = Math.max(maxY, sm.origin_y + sm.height_m);
    }
  }

  if (minX === Infinity) {
    btnResetView.click();
    return;
  }

  // Include robot current pose
  minX = Math.min(minX, currentPose[0] - 1.0);
  maxX = Math.max(maxX, currentPose[0] + 1.0);
  minY = Math.min(minY, currentPose[1] - 1.0);
  maxY = Math.max(maxY, currentPose[1] + 1.0);

  const rect = container.getBoundingClientRect();
  const mapW = maxX - minX;
  const mapH = maxY - minY;

  const scaleX = (rect.width * 0.8) / mapW;
  const scaleY = (rect.height * 0.8) / mapH;
  scale = Math.min(Math.max(Math.min(scaleX, scaleY), 10.0), 150.0);

  const midX = (minX + maxX) / 2;
  const midY = (minY + maxY) / 2;
  panX = rect.width / 2 - midX * scale;
  panY = rect.height / 2 + midY * scale;

  setFollowMode(false);
  updateScaleRuler();
  render();
  showToast("Map framed to viewport", "info");
}

function updateScaleRuler() {
  // Find a round distance in meters (0.5, 1, 2, 5, 10) that gives 50-120px bar
  const candidateMeters = [0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0];
  let bestDist = 1.0;
  for (const d of candidateMeters) {
    const px = d * scale;
    if (px >= 45 && px <= 140) {
      bestDist = d;
      break;
    }
  }
  const barPx = Math.round(bestDist * scale);
  scaleRulerBar.style.width = `${barPx}px`;
  scaleRulerLabel.textContent = `${bestDist >= 1.0 ? bestDist.toFixed(1) : bestDist.toFixed(2)} m`;
}

// Layer Toggles
function setupLayerToggle(btn, layerKey) {
  btn.addEventListener("click", () => {
    layers[layerKey] = !layers[layerKey];
    btn.classList.toggle("active", layers[layerKey]);
    render();
  });
}
setupLayerToggle(btnToggleGrid, "grid");
setupLayerToggle(btnToggleRings, "rings");
setupLayerToggle(btnToggleFan, "fan");
setupLayerToggle(btnTogglePts, "points");
setupLayerToggle(btnToggleTrail, "trail");
setupLayerToggle(btnToggleFloor, "floor");

// --------------------------------------------------------------------------
// Main Render Loop
// --------------------------------------------------------------------------
function render() {
  const rect = container.getBoundingClientRect();
  const width = rect.width;
  const height = rect.height;

  // Clear canvas background
  ctx.clearRect(0, 0, width, height);

  // 1. Draw Architectural Coordinate Grid (Light Theme)
  if (layers.grid) {
    drawGrid(width, height);
  }

  // 2. Draw World Origin Coordinate Marker
  drawWorldOrigin();

  // 3. Draw Submaps (Floorplan: Free Space Floor + Obstacle Walls)
  if (submapsList && submapsList.length > 0) {
    drawSubmaps();
  }

  // 4. Draw Robot Trajectory History Trail
  if (layers.trail && trajectory.length > 1) {
    drawTrajectory();
  }

  // 5. Draw Radar Range Rings around robot
  if (layers.rings) {
    drawRangeRings();
  }

  // 6. Draw Translucent Laser Fan Sweep
  if (layers.fan && livePts && livePts.length > 0) {
    drawLaserFan();
  }

  // 7. Draw Live LiDAR Hit Points
  if (layers.points && livePts && livePts.length > 0) {
    drawLivePoints();
  }

  // 8. Draw Robot Footprint & Direction Heading
  drawRobot(currentPose[0], currentPose[1], currentPose[2]);
}

// --------------------------------------------------------------------------
// Canvas Drawing Subroutines (Light Theme Precision)
// --------------------------------------------------------------------------
function drawGrid(w, h) {
  const step = scale * 1.0; // 1 meter major grid
  const minorStep = step / 5; // 0.2 meter minor grid

  // Minor Grid
  ctx.beginPath();
  ctx.strokeStyle = "rgba(226, 232, 240, 0.7)"; // slate-200
  ctx.lineWidth = 1;
  const startMinorX = panX % minorStep;
  for (let x = startMinorX; x < w; x += minorStep) {
    ctx.moveTo(x, 0);
    ctx.lineTo(x, h);
  }
  const startMinorY = panY % minorStep;
  for (let y = startMinorY; y < h; y += minorStep) {
    ctx.moveTo(0, y);
    ctx.lineTo(w, y);
  }
  ctx.stroke();

  // Major 1-Meter Grid
  ctx.beginPath();
  ctx.strokeStyle = "rgba(203, 213, 225, 0.9)"; // slate-300
  ctx.lineWidth = 1.2;
  const startGridX = panX % step;
  for (let x = startGridX; x < w; x += step) {
    ctx.moveTo(x, 0);
    ctx.lineTo(x, h);
  }
  const startGridY = panY % step;
  for (let y = startGridY; y < h; y += step) {
    ctx.moveTo(0, y);
    ctx.lineTo(w, y);
  }
  ctx.stroke();
}

function drawWorldOrigin() {
  const [ox, oy] = worldToScreen(0, 0);
  ctx.lineWidth = 2.0;

  // X Axis (Red / +X Right)
  ctx.beginPath();
  ctx.strokeStyle = "#ef4444";
  ctx.moveTo(ox, oy);
  ctx.lineTo(ox + 35, oy);
  ctx.stroke();

  // Y Axis (Green / +Y Up)
  ctx.beginPath();
  ctx.strokeStyle = "#10b981";
  ctx.moveTo(ox, oy);
  ctx.lineTo(ox, oy - 35);
  ctx.stroke();

  // Origin pin
  ctx.fillStyle = "#0f172a";
  ctx.beginPath();
  ctx.arc(ox, oy, 3.5, 0, Math.PI * 2);
  ctx.fill();
}

function drawRangeRings() {
  const [rx, ry] = worldToScreen(currentPose[0], currentPose[1]);
  const ringDistances = [1.0, 2.0, 3.0, 5.0, 8.0, 10.0];

  ctx.lineWidth = 1;
  ctx.setLineDash([4, 4]);

  for (const dist of ringDistances) {
    const rPixels = dist * scale;
    ctx.strokeStyle = "rgba(37, 99, 235, 0.18)";
    ctx.beginPath();
    ctx.arc(rx, ry, rPixels, 0, Math.PI * 2);
    ctx.stroke();

    // Distance Label
    ctx.fillStyle = "rgba(71, 85, 105, 0.8)";
    ctx.font = "10px JetBrains Mono";
    ctx.fillText(`${dist}m`, rx + rPixels + 4, ry - 3);
  }
  ctx.setLineDash([]);
}

function drawSubmaps() {
  // Disable smoothing for crisp pixel-perfect occupancy grid cells
  ctx.imageSmoothingEnabled = false;

  for (const sm of submapsList) {
    // 1. Draw GPU-accelerated rasterized submap image (Floor + Walls)
    if (layers.floor && sm.png && submapImages[sm.id] && submapImages[sm.id].complete) {
      const img = submapImages[sm.id];
      // World bounds: bottom-left (origin_x, origin_y), top-left (origin_x, origin_y + height_m)
      const [sx, sy] = worldToScreen(sm.origin_x, sm.origin_y + sm.height_m);
      const sWidth = sm.width_m * scale;
      const sHeight = sm.height_m * scale;
      ctx.drawImage(img, sx, sy, sWidth, sHeight);
    } else if (sm.cells && sm.cells.length > 0) {
      // Fallback vector drawing of obstacle cells
      let fill = "#1e293b"; // Dark slate walls
      if (sm.is_unlinked) fill = "#4f46e5"; // Indigo for Room B
      ctx.fillStyle = fill;
      const cellPx = Math.max(scale * (sm.resolution || 0.05), 2.0);
      for (let i = 0; i < sm.cells.length; i++) {
        const pt = sm.cells[i];
        const [sx, sy] = worldToScreen(pt[0], pt[1]);
        ctx.fillRect(sx - cellPx / 2, sy - cellPx / 2, cellPx, cellPx);
      }
    }

    // 2. Draw subtle boundary for active submap
    if (sm.is_active && sm.origin_x !== undefined) {
      const [bx, by] = worldToScreen(sm.origin_x, sm.origin_y + sm.height_m);
      const bw = sm.width_m * scale;
      const bh = sm.height_m * scale;
      ctx.strokeStyle = "rgba(5, 150, 105, 0.25)";
      ctx.lineWidth = 1.5;
      ctx.setLineDash([6, 6]);
      ctx.strokeRect(bx, by, bw, bh);
      ctx.setLineDash([]);
    }
  }

  ctx.imageSmoothingEnabled = true;
}

function drawTrajectory() {
  ctx.beginPath();
  const [p0x, p0y] = worldToScreen(trajectory[0][0], trajectory[0][1]);
  ctx.moveTo(p0x, p0y);
  for (let i = 1; i < trajectory.length; i++) {
    const [px, py] = worldToScreen(trajectory[i][0], trajectory[i][1]);
    ctx.lineTo(px, py);
  }
  ctx.strokeStyle = "#2563eb"; // Royal Blue trail
  ctx.lineWidth = 2.5;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.stroke();

  // Waypoint markers
  ctx.fillStyle = "#1d4ed8";
  for (let i = 0; i < trajectory.length; i += 4) {
    const [wx, wy] = worldToScreen(trajectory[i][0], trajectory[i][1]);
    ctx.beginPath();
    ctx.arc(wx, wy, 2.5, 0, Math.PI * 2);
    ctx.fill();
  }
}

function drawLaserFan() {
  const [rx, ry] = worldToScreen(currentPose[0], currentPose[1]);
  ctx.save();
  ctx.beginPath();
  ctx.moveTo(rx, ry);
  for (let i = 0; i < livePts.length; i += 2) {
    const [px, py] = worldToScreen(livePts[i][0], livePts[i][1]);
    ctx.lineTo(px, py);
  }
  ctx.closePath();
  ctx.fillStyle = "rgba(37, 99, 235, 0.07)"; // Soft light-blue fan
  ctx.fill();
  ctx.restore();
}

function drawLivePoints() {
  const n = livePts.length;
  ctx.fillStyle = "#ef4444"; // Vivid red laser hit points

  for (let i = 0; i < n; i++) {
    const [sx, sy] = worldToScreen(livePts[i][0], livePts[i][1]);
    ctx.fillRect(sx - 1.5, sy - 1.5, 3, 3);
  }
}

function drawRobot(rx, ry, rtheta) {
  const [sx, sy] = worldToScreen(rx, ry);
  const radius = 13;

  // Outer ambient ring
  ctx.beginPath();
  ctx.arc(sx, sy, radius + 5, 0, Math.PI * 2);
  ctx.strokeStyle = "rgba(37, 99, 235, 0.25)";
  ctx.lineWidth = 2;
  ctx.stroke();

  // Robot chassis disc
  ctx.beginPath();
  ctx.arc(sx, sy, radius, 0, Math.PI * 2);
  ctx.fillStyle = "#ffffff";
  ctx.fill();
  ctx.strokeStyle = "#2563eb";
  ctx.lineWidth = 3.0;
  ctx.stroke();

  // Directional Heading Indicator (Screen Y is inverted: -rtheta)
  const headingLength = 28;
  const hx = sx + Math.cos(-rtheta) * headingLength;
  const hy = sy + Math.sin(-rtheta) * headingLength;

  ctx.beginPath();
  ctx.moveTo(sx, sy);
  ctx.lineTo(hx, hy);
  ctx.strokeStyle = "#f59e0b"; // Amber directional arrow
  ctx.lineWidth = 3.5;
  ctx.lineCap = "round";
  ctx.stroke();

  // Arrow Head
  const arrowSize = 7;
  const angle = -rtheta;
  ctx.beginPath();
  ctx.moveTo(hx, hy);
  ctx.lineTo(
    hx - arrowSize * Math.cos(angle - Math.PI / 6),
    hy - arrowSize * Math.sin(angle - Math.PI / 6)
  );
  ctx.lineTo(
    hx - arrowSize * Math.cos(angle + Math.PI / 6),
    hy - arrowSize * Math.sin(angle + Math.PI / 6)
  );
  ctx.closePath();
  ctx.fillStyle = "#f59e0b";
  ctx.fill();

  // Center axle pin
  ctx.beginPath();
  ctx.arc(sx, sy, 3.5, 0, Math.PI * 2);
  ctx.fillStyle = "#2563eb";
  ctx.fill();
}

// --------------------------------------------------------------------------
// WebSocket Telemetry Communication
// --------------------------------------------------------------------------
let ws = null;
let reconnectTimer = null;

function connectWebSocket() {
  if (reconnectTimer) clearTimeout(reconnectTimer);

  const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
  ws = new WebSocket(`${protocol}//${window.location.host}/ws`);

  ws.onopen = () => {
    diagConn.textContent = "Live";
    diagConn.className = "diag-pill ok";
    showToast("Connected to LiDAR SLAM server", "success");
  };

  ws.onclose = () => {
    diagConn.textContent = "Reconnecting";
    diagConn.className = "diag-pill warn";
    reconnectTimer = setTimeout(connectWebSocket, 2000);
  };

  ws.onerror = () => {
    diagConn.textContent = "Error";
    diagConn.className = "diag-pill warn";
  };

  ws.onmessage = (event) => {
    try {
      const msg = JSON.parse(event.data);
      if (msg.type === "telemetry") {
        updateTelemetry(msg);
      } else if (msg.event === "config" || msg.event === "config_updated") {
        updateConfigUI(msg);
      } else if (msg.event === "saved") {
        showToast(`Map saved successfully: ${msg.name}`, "success");
      } else if (msg.event === "exported") {
        showToast(`Exported to ROS: ${msg.name}`, "success");
      } else if (msg.event === "loaded") {
        showToast(`Map loaded: ${msg.name}. Relocalizing...`, "info");
      } else if (msg.event === "reset_complete") {
        trajectory = [];
        livePts = [];
        submapsList = [];
        for (const k in submapImages) delete submapImages[k];
        render();
        showToast("SLAM system reset to clean state", "success");
      } else if (msg.event === "error") {
        showToast(`Error: ${msg.message}`, "error");
      }
    } catch (e) {
      console.error("Message parse error:", e);
    }
  };
}
connectWebSocket();

// --------------------------------------------------------------------------
// Telemetry Updates
// --------------------------------------------------------------------------
function updateTelemetry(data) {
  // 1. Robot Pose
  if (data.pose) {
    currentPose = data.pose;
    poseX.textContent = `X: ${currentPose[0] >= 0 ? "+" : ""}${currentPose[0].toFixed(2)}m`;
    poseY.textContent = `Y: ${currentPose[1] >= 0 ? "+" : ""}${currentPose[1].toFixed(2)}m`;

    let deg = ((currentPose[2] * 180.0) / Math.PI) % 360.0;
    if (deg < 0) deg += 360.0;
    poseYaw.textContent = `θ: ${deg.toFixed(1)}°`;

    // Compass dial rotation
    compassNeedle.style.transform = `rotate(${deg}deg)`;
    compassDeg.textContent = `${deg.toFixed(1)}°`;

    // Record trajectory
    if (trajectory.length === 0) {
      trajectory.push([currentPose[0], currentPose[1]]);
    } else {
      const last = trajectory[trajectory.length - 1];
      const dist = Math.hypot(currentPose[0] - last[0], currentPose[1] - last[1]);
      if (dist > 0.04) {
        trajectory.push([currentPose[0], currentPose[1]]);
        if (trajectory.length > 1200) trajectory.shift();
      }
    }

    // Smooth auto-follow
    if (followRobot) {
      const rect = container.getBoundingClientRect();
      const targetPanX = rect.width / 2 - currentPose[0] * scale;
      const targetPanY = rect.height / 2 + currentPose[1] * scale;
      panX += (targetPanX - panX) * 0.25;
      panY += (targetPanY - panY) * 0.25;
    }
  }

  // 2. Status Badge
  const st = data.status || "TRACKING";
  statusText.textContent = st.replace(/_/g, " ");
  statusBadge.className = "status-pill";
  if (st.includes("TRACKING")) statusBadge.classList.add("status-tracking");
  else if (st.includes("MERGE")) statusBadge.classList.add("status-merged");
  else if (st.includes("LOCALIZ")) statusBadge.classList.add("status-relocalizing");
  else if (st.includes("NEW")) statusBadge.classList.add("status-new-room");
  else statusBadge.classList.add("status-kidnapped");

  // 3. Confidence Meter
  const conf = Math.max(0, Math.min(100, Math.round((data.confidence || 0) * 100)));
  confBar.style.width = `${conf}%`;
  confVal.textContent = `${conf}%`;
  if (conf > 70) {
    confBar.style.background = "linear-gradient(90deg, #10b981, #059669)";
    confVal.style.color = "#059669";
  } else if (conf > 40) {
    confBar.style.background = "linear-gradient(90deg, #f59e0b, #d97706)";
    confVal.style.color = "#d97706";
  } else {
    confBar.style.background = "linear-gradient(90deg, #ef4444, #dc2626)";
    confVal.style.color = "#dc2626";
  }

  // 4. Counts & Diagnostics
  if (data.mapped_area_m2 !== undefined) {
    areaVal.textContent = `${data.mapped_area_m2.toFixed(1)} m²`;
    diagArea.textContent = `${data.mapped_area_m2.toFixed(1)} m²`;
  }
  if (data.distance_traveled_m !== undefined) {
    distanceVal.textContent = `${data.distance_traveled_m.toFixed(2)}m`;
    diagTravel.textContent = `${data.distance_traveled_m.toFixed(2)} m`;
  }
  if (data.num_submaps !== undefined) submapsVal.textContent = data.num_submaps;
  if (data.num_keyframes !== undefined) keyframesVal.textContent = data.num_keyframes;
  if (data.mean_residual !== undefined) diagResidual.textContent = `${data.mean_residual.toFixed(3)} m`;

  if (data.is_degenerate) {
    diagDegen.textContent = "Corridor Warning";
    diagDegen.className = "diag-pill warn";
  } else {
    diagDegen.textContent = "Constrained (OK)";
    diagDegen.className = "diag-pill ok";
  }

  if (data.pts_world) {
    livePts = data.pts_world;
    diagPtsCount.textContent = `${livePts.length} pts`;
  }

  // 5. Submaps & PNG Image Cache
  if (data.submaps) {
    submapsList = data.submaps;
    const active = submapsList.find(s => s.is_active);
    if (active) diagActiveSubmap.textContent = `Submap ${active.id}`;

    // Update Image objects for each submap with PNG base64
    for (const sm of submapsList) {
      if (sm.png) {
        if (!submapImages[sm.id]) {
          const img = new Image();
          img.onload = () => render();
          img.src = "data:image/png;base64," + sm.png;
          submapImages[sm.id] = img;
        } else if (sm.is_active) {
          // Refresh active submap image
          submapImages[sm.id].src = "data:image/png;base64," + sm.png;
        }
      }
    }
  }

  // 6. FPS Calculation
  frameCount++;
  const now = performance.now();
  if (now - lastFrameTime >= 1000) {
    currentFps = Math.round((frameCount * 1000) / (now - lastFrameTime));
    fpsVal.textContent = currentFps;
    frameCount = 0;
    lastFrameTime = now;
  }

  render();
}

// --------------------------------------------------------------------------
// Sensor Orientation & Calibration Handlers
// --------------------------------------------------------------------------
function updateConfigUI(cfg) {
  if (cfg.inverted !== undefined) {
    currentInverted = Boolean(cfg.inverted);
    btnDirCCW.classList.toggle("active", currentInverted);
    btnDirCW.classList.toggle("active", !currentInverted);
  }
  if (cfg.angle_offset_deg !== undefined) {
    currentAngleOffset = Number(cfg.angle_offset_deg);
    offsetButtons.forEach(btn => {
      const val = Number(btn.getAttribute("data-offset"));
      btn.classList.toggle("active", Math.abs(val - currentAngleOffset) < 1.0);
    });
  }
}

btnDirCCW.addEventListener("click", () => {
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify({ action: "set_lidar_config", inverted: true }));
    showToast("Rotation: Counter-Clockwise (REP-103 Inverted)", "info");
  }
});

btnDirCW.addEventListener("click", () => {
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify({ action: "set_lidar_config", inverted: false }));
    showToast("Rotation: Clockwise (Direct Hardware Stream)", "warn");
  }
});

offsetButtons.forEach(btn => {
  btn.addEventListener("click", () => {
    const offset = Number(btn.getAttribute("data-offset"));
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ action: "set_lidar_config", angle_offset_deg: offset }));
      showToast(`Mounting angle offset set to ${offset}°`, "info");
    }
  });
});

// --------------------------------------------------------------------------
// Session Management Buttons
// --------------------------------------------------------------------------
document.getElementById("btn-save").addEventListener("click", () => {
  const name = mapNameInput.value.trim() || "session_saved";
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify({ action: "save", name }));
  }
});

document.getElementById("btn-export").addEventListener("click", () => {
  const name = mapNameInput.value.trim() || "session_saved";
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify({ action: "export", name }));
  }
});

document.getElementById("btn-load").addEventListener("click", () => {
  const name = mapNameInput.value.trim();
  if (!name) {
    showToast("Please enter a valid session name to load", "warn");
    return;
  }
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify({ action: "load", name }));
  }
});

document.getElementById("btn-clear-map").addEventListener("click", () => {
  if (confirm("Reset current SLAM session and start a new map?")) {
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ action: "reset_slam" }));
    }
  }
});

// --------------------------------------------------------------------------
// Keyboard Shortcuts
// --------------------------------------------------------------------------
window.addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT") return;
  const key = e.key.toLowerCase();

  if (key === "f") {
    setFollowMode(!followRobot);
  } else if (key === "c") {
    btnFitMap.click();
  } else if (key === "r") {
    btnResetView.click();
  } else if (key === "g") {
    btnToggleGrid.click();
  } else if (key === "+" || key === "=") {
    btnZoomIn.click();
  } else if (key === "-" || key === "_") {
    btnZoomOut.click();
  }
});

// --------------------------------------------------------------------------
// Toast Notification System
// --------------------------------------------------------------------------
function showToast(message, type = "info") {
  const shelf = document.getElementById("toast-container");
  const toast = document.createElement("div");
  toast.className = `toast toast-${type}`;
  toast.textContent = message;

  shelf.appendChild(toast);
  setTimeout(() => {
    toast.style.opacity = "0";
    toast.style.transform = "translateY(8px)";
    toast.style.transition = "all 0.25s ease";
    setTimeout(() => toast.remove(), 250);
  }, 3200);
}
