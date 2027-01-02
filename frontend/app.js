const API = "";
const MAX_OBJECTS = 10;

const statusEl = document.getElementById("status");
const previewEl = document.getElementById("preview");
const dotCanvas = document.getElementById("dotOverlay");
const dotCtx = dotCanvas.getContext("2d");
const frameInfoEl = document.getElementById("frameInfo");
const tidChipsEl = document.getElementById("tidChips");
const maskChipsEl = document.getElementById("maskChips");
const startFrameEl = document.getElementById("startFrame");
const addObjectsModeEl = document.getElementById("addObjectsMode");
const trackBtn = document.getElementById("trackBtn");
const stopBtn = document.getElementById("stopBtn");
const activePtsInfoEl = document.getElementById("activePtsInfo");
const groupsInfoEl = document.getElementById("groupsInfo");

let coords = [];
let modes = [];
let cGroups = [];
let mGroups = [];
let isTracking = false;
let isCanvasLocked = false;
let trackAbort = null;

function setCanvasLocked(locked) {
  isCanvasLocked = locked;
  previewEl.classList.toggle("locked", locked);
}

function setStatus(msg, isErr = false) {
  statusEl.textContent = msg;
  statusEl.className = isErr ? "err" : "";
}

function showBase64(b64, mime = "image/png") {
  previewEl.src = `data:${mime};base64,${b64}`;
  previewEl.style.display = "block";
}

function syncOverlaySize() {
  const { naturalWidth: w, naturalHeight: h } = previewEl;
  if (!w || (dotCanvas.width === w && dotCanvas.height === h)) return;
  dotCanvas.width = w;
  dotCanvas.height = h;
  redrawDots();
}

previewEl.addEventListener("load", syncOverlaySize);
window.addEventListener("resize", redrawDots);

function redrawDots() {
  dotCtx.clearRect(0, 0, dotCanvas.width, dotCanvas.height);

  cGroups.forEach((grp, gIdx) => {
    const mGrp = mGroups[gIdx] || [];
    grp.forEach(([x, y], i) => {
      dotCtx.beginPath();
      dotCtx.arc(x, y, 7, 0, Math.PI * 2);
      dotCtx.fillStyle = mGrp[i] === 1 ? "rgba(0,153,255,0.55)" : "rgba(255,80,80,0.55)";
      dotCtx.fill();
    });
  });

  coords.forEach(([x, y], i) => {
    dotCtx.beginPath();
    dotCtx.arc(x, y, 8, 0, Math.PI * 2);
    dotCtx.fillStyle = modes[i] === 1 ? "#0099ff" : "#ff5050";
    dotCtx.fill();
    dotCtx.lineWidth = 2;
    dotCtx.strokeStyle = "#fff";
    dotCtx.stroke();
  });

  activePtsInfoEl.textContent = `Current: ${coords.length} pts`;
  groupsInfoEl.textContent = `Groups: ${cGroups.length}`;
}

function resetPointState() {
  coords = [];
  modes = [];
  cGroups = [];
  mGroups = [];
  redrawDots();
}

function getSelectedMode() {
  const el = document.querySelector('input[name="pointMode"]:checked');
  return el ? parseInt(el.value, 10) : 1;
}

function recordClick(e, forcedMode = null) {
  if (isTracking || isCanvasLocked || !previewEl.naturalWidth) return;
  const rect = previewEl.getBoundingClientRect();
  const x = Math.round(((e.clientX - rect.left) * previewEl.naturalWidth) / rect.width);
  const y = Math.round(((e.clientY - rect.top) * previewEl.naturalHeight) / rect.height);
  const mode = forcedMode !== null ? forcedMode : getSelectedMode();
  coords.push([x, y]);
  modes.push(mode);
  redrawDots();
  setStatus(`Added ${mode === 1 ? "Positive" : "Negative"} point at (${x}, ${y})`);
}

previewEl.addEventListener("click", (e) => recordClick(e, null));
previewEl.addEventListener("contextmenu", (e) => {
  e.preventDefault();
  recordClick(e, 0);
});

function undoLastClick() {
  if (isCanvasLocked) return;
  if (coords.length > 0) {
    coords.pop();
    modes.pop();
    redrawDots();
  }
}

function addNewObjectGroup() {
  if (isCanvasLocked) return;
  if (coords.length > 0) {
    cGroups.push([...coords]);
    mGroups.push([...modes]);
    coords = [];
    modes = [];
    redrawDots();
    setStatus(`Saved point group #${cGroups.length}. Click points for the next object.`);
  } else {
    setStatus("Click at least one point before adding a group.", true);
  }
}

function renderTidChips(boxesObj) {
  tidChipsEl.innerHTML = "";
  Object.keys(boxesObj || {}).forEach((tid) => {
    const btn = document.createElement("button");
    btn.className = "danger";
    btn.textContent = `✕ TID:${tid}`;
    btn.onclick = () => deleteTid(tid);
    tidChipsEl.appendChild(btn);
  });
}

function renderMaskChips(objectIds, slotsUsed = null, deletedIds = []) {
  maskChipsEl.innerHTML = "";
  const activeCount = objectIds ? objectIds.length : 0;
  const used = slotsUsed !== null ? slotsUsed : activeCount;
  const remaining = Math.max(0, MAX_OBJECTS - used);

  const note = document.createElement("div");
  note.style.cssText = "font-size:12px;color:#b45309;margin-bottom:4px;width:100%;";
  let text = `${used}/${MAX_OBJECTS} slots used · ${remaining} left`;
  if (deletedIds && deletedIds.length > 0) {
    text += ` (${deletedIds.length} muted — slot burned)`;
  }
  note.textContent = text;
  maskChipsEl.appendChild(note);

  if (!activeCount) {
    const empty = document.createElement("span");
    empty.style.cssText = "font-size:12px;color:#777;";
    empty.textContent = "None";
    maskChipsEl.appendChild(empty);
    return;
  }

  objectIds.forEach((id) => {
    const btn = document.createElement("button");
    btn.className = "danger";
    btn.textContent = `✕ ID:${id}`;
    btn.onclick = () => deleteMask(id);
    maskChipsEl.appendChild(btn);
  });
}

async function apiFetch(path, options = {}) {
  const res = await fetch(`${API}${path}`, options);
  const data = await res.json();
  if (!res.ok) throw new Error(data.detail || JSON.stringify(data));
  return data;
}

// 1. Upload Video
document.getElementById("videoInput").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  setStatus("Uploading video and extracting first frame...");
  const form = new FormData();
  form.append("file", file);
  try {
    const data = await apiFetch("/video", { method: "POST", body: form });
    frameInfoEl.textContent = `Video: ${data.width}×${data.height} | ${data.total_frames} frames @ ${data.fps.toFixed(1)} FPS`;
    startFrameEl.value = 0;
    addObjectsModeEl.checked = false;
    setCanvasLocked(false);
    resetPointState();
    showBase64(data.preview_b64);
    renderTidChips({});
    renderMaskChips([], 0, []);
    setStatus("Video loaded. Click on the image, run GroundingDINO, or enter direct boxes.");
  } catch (err) {
    setStatus(`Error: ${err.message}`, true);
  }
});

// 2. SAM Points
async function runSamPoints() {
  if (isCanvasLocked) return setStatus("Tracking finished. Click Restart All to edit frame 0.", true);
  const sendCoords = [...cGroups];
  const sendModes = [...mGroups];
  if (coords.length > 0) {
    sendCoords.push([...coords]);
    sendModes.push([...modes]);
  }
  if (sendCoords.length === 0) {
    return setStatus("Click at least one point on the image first.", true);
  }

  setStatus("Running SAM on clicked points...");
  try {
    const data = await apiFetch("/segment/sam/points", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        coords_groups: sendCoords,
        modes_groups: sendModes,
      }),
    });
    resetPointState();
    showBase64(data.preview_b64);
    renderMaskChips(data.object_ids, data.slots_used, data.deleted_ids);
    setStatus(`SAM segmented ${data.mask_count} mask(s): IDs ${JSON.stringify(data.object_ids)}`);
  } catch (err) {
    setStatus(`Error: ${err.message}`, true);
  }
}

// 3. GroundingDINO
async function runGdino() {
  if (isCanvasLocked) return setStatus("Tracking finished. Click Restart All to edit frame 0.", true);
  const caption = document.getElementById("caption").value.trim();
  if (!caption) return setStatus("Enter a caption first.", true);
  setStatus("Running GroundingDINO...");
  try {
    const data = await apiFetch("/detect/gdino", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        caption,
        box_threshold: parseFloat(document.getElementById("boxThresh").value),
        text_threshold: parseFloat(document.getElementById("textThresh").value),
      }),
    });
    showBase64(data.preview_b64);
    renderTidChips(data.boxes);
    setStatus(`GDINO found ${data.box_count} box(es). Click a TID chip to drop it.`);
  } catch (err) {
    setStatus(`Error: ${err.message}`, true);
  }
}

async function deleteTid(tid) {
  try {
    const data = await apiFetch(`/detect/gdino/${tid}`, { method: "DELETE" });
    showBase64(data.preview_b64);
    renderTidChips(data.boxes);
    setStatus(`Deleted TID:${tid}. Remaining: ${data.box_count}`);
  } catch (err) {
    setStatus(`Error: ${err.message}`, true);
  }
}

async function runSamFromGdino() {
  if (isCanvasLocked) return setStatus("Tracking finished. Click Restart All to edit frame 0.", true);
  setStatus("Running SAM on remaining GDINO boxes...");
  try {
    const data = await apiFetch("/segment/sam/boxes", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({}),
    });
    showBase64(data.preview_b64);
    renderMaskChips(data.object_ids, data.slots_used, data.deleted_ids);
    setStatus(`SAM segmented ${data.mask_count} mask(s): IDs ${JSON.stringify(data.object_ids)}`);
  } catch (err) {
    setStatus(`Error: ${err.message}`, true);
  }
}

// 4. Direct SAM Boxes
async function runSamDirectBoxes() {
  if (isCanvasLocked) return setStatus("Tracking finished. Click Restart All to edit frame 0.", true);
  setStatus("Running SAM on direct boxes...");
  try {
    const boxes = JSON.parse(document.getElementById("directBoxes").value);
    const data = await apiFetch("/segment/sam/boxes", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ boxes }),
    });
    showBase64(data.preview_b64);
    renderMaskChips(data.object_ids, data.slots_used, data.deleted_ids);
    setStatus(`SAM segmented ${data.mask_count} mask(s): IDs ${JSON.stringify(data.object_ids)}`);
  } catch (err) {
    setStatus(`Error: ${err.message}`, true);
  }
}

// 5. Delete mask (1-indexed, pre-tracking auto left-shift)
async function deleteMask(id) {
  try {
    const data = await apiFetch(`/masks/${id}`, { method: "DELETE" });
    showBase64(data.preview_b64);
    renderMaskChips(data.object_ids, data.slots_used, data.deleted_ids);
    setStatus(`Deleted ID:${id}. Remaining IDs: ${JSON.stringify(data.object_ids)}`);
  } catch (err) {
    setStatus(`Error: ${err.message}`, true);
  }
}

// 6. DeAOT Tracking Stream (SSE via fetch)
async function startTracking() {
  if (isCanvasLocked) return setStatus("Tracking already finished. Click Restart All first.", true);
  isTracking = true;
  resetPointState();
  trackBtn.disabled = true;
  stopBtn.disabled = false;
  trackAbort = new AbortController();
  setStatus("Starting DeAOT tracker (lazy-loading if first run)...");

  try {
    const res = await fetch(`${API}/track/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        start_frame: parseInt(startFrameEl.value, 10) || 0,
        add_objects_mode: addObjectsModeEl.checked,
      }),
      signal: trackAbort.signal,
    });

    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail || JSON.stringify(err));
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const parts = buffer.split("\n\n");
      buffer = parts.pop();

      for (const part of parts) {
        const line = part.trim();
        if (!line.startsWith("data:")) continue;
        const payload = JSON.parse(line.slice(5).trim());
        if (payload.done) {
          startFrameEl.value = payload.stopped_at;
          if (payload.completed) {
            if (payload.preview_b64) showBase64(payload.preview_b64, payload.mime || "image/jpeg");
            setCanvasLocked(true);
            setStatus(`Tracking complete at frame ${payload.stopped_at}. Canvas locked — download video or click Restart All.`);
          } else {
            setCanvasLocked(false);
            setStatus(`Tracking paused at frame ${payload.stopped_at}. Click points to add new objects or resume.`);
          }
        } else {
          if (payload.preview_b64) showBase64(payload.preview_b64, payload.mime || "image/jpeg");
          if (payload.frame_idx !== undefined) {
            startFrameEl.value = payload.frame_idx;
            renderMaskChips(payload.object_ids || [], payload.slots_used ?? null, payload.deleted_ids || []);
            setStatus(`Tracking frame ${payload.frame_idx} | Active IDs: ${JSON.stringify(payload.object_ids || [])}`);
          }
        }
      }
    }
  } catch (err) {
    if (err.name !== "AbortError") setStatus(`Error: ${err.message}`, true);
  } finally {
    isTracking = false;
    trackBtn.disabled = false;
    stopBtn.disabled = true;
    trackAbort = null;
  }
}

async function stopTracking() {
  try {
    const data = await apiFetch("/track/stop", { method: "POST" });
    startFrameEl.value = data.stopped_at_frame;
    addObjectsModeEl.checked = true;
    setCanvasLocked(false);
    setStatus(`Stopped at frame ${data.stopped_at_frame}. Click on the image to add new objects, then hit Track.`);
  } catch (err) {
    setStatus(`Error: ${err.message}`, true);
  }
}

async function restartTracker() {
  try {
    const data = await apiFetch("/track/restart", { method: "POST" });
    startFrameEl.value = 0;
    addObjectsModeEl.checked = false;
    setCanvasLocked(false);
    resetPointState();
    renderTidChips({});
    renderMaskChips([], 0, []);
    if (data.preview_b64) showBase64(data.preview_b64);
    setStatus("Tracker restarted — back to clean frame 0.");
  } catch (err) {
    setStatus(`Error: ${err.message}`, true);
  }
}