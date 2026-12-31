import base64
import json
import os
import tempfile
import threading
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse

from inference.dino_detector import Detector
from inference.sam_segmentor import Segmentor
from src.config import deaot_args, dino_args, sam_args
from src.schemas import GdinoRequest, SamBoxesRequest, SamPointsRequest, TrackRequest
from src.vis import encode_overlay_b64

MAX_OBJECTS = 10
_palette = None


def _get_palette(device, dtype):
    global _palette
    if _palette is None or _palette.device != device or _palette.dtype != dtype:
        g = torch.Generator().manual_seed(200)
        colors = (torch.rand(255, 3, generator=g) * 0.7 + 0.3) * 255
        colors = colors.to(dtype)
        black = torch.zeros(1, 3, dtype=dtype)
        _palette = torch.cat([black, colors], dim=0).to(device)
    return _palette


@torch.no_grad()
def draw_mask(
    frame: torch.Tensor,
    mask: torch.Tensor,
    alpha: float = 0.5,
    outline_color=(255, 0, 0),
    outline_thickness: int = 2,
) -> torch.Tensor:
    """Mutates `frame` (H, W, 3) uint8 in place using 1-indexed `mask` (0=bg, >0=obj_id)."""
    device = frame.device
    mask = mask.to(device).long()
    binary_mask = mask != 0

    palette = _get_palette(device, frame.dtype)
    colors = palette[mask].float()
    frame_f = frame.float()

    blended = torch.where(
        binary_mask.unsqueeze(-1),
        frame_f * (1 - alpha) + colors * alpha,
        frame_f,
    )
    frame.copy_(blended.to(frame.dtype))

    m = mask.float().unsqueeze(0).unsqueeze(0)
    padded = F.pad(m, (1, 1, 1, 1), mode="replicate")
    up, down = padded[..., :-2, 1:-1], padded[..., 2:, 1:-1]
    left, right = padded[..., 1:-1, :-2], padded[..., 1:-1, 2:]
    boundary = (m != up) | (m != down) | (m != left) | (m != right)
    boundary = boundary.squeeze(0).squeeze(0) & binary_mask

    if outline_thickness > 1:
        radius = outline_thickness // 2
        kernel = 2 * radius + 1
        b = boundary.float().unsqueeze(0).unsqueeze(0)
        b = F.max_pool2d(b, kernel_size=kernel, stride=1, padding=radius)
        boundary = b.squeeze(0).squeeze(0) > 0

    color_t = torch.tensor(outline_color, dtype=frame.dtype, device=device)
    frame[boundary] = color_t
    return frame


def render_masks_with_labels(
    frame_rgb: np.ndarray,
    label_mask_np: np.ndarray,
    object_ids: list[int],
    device: str,
    show_labels: bool = True,
) -> str:
    """GPU-native draw_mask() (with red outline) + optional ID:x text labels -> base64 PNG."""
    ft = torch.from_numpy(frame_rgb.copy()).to(device, non_blocking=True)
    mt = torch.as_tensor(label_mask_np, dtype=torch.uint8, device=device)

    rendered_rgb = draw_mask(ft, mt).cpu().numpy()
    rendered_bgr = cv2.cvtColor(rendered_rgb, cv2.COLOR_RGB2BGR)

    if show_labels:
        for obj_id in object_ids:
            m = label_mask_np == obj_id
            if np.any(m):
                ys, xs = np.where(m)
                cx, cy = int(xs.mean()), int(ys.mean())
                cv2.putText(
                    rendered_bgr,
                    f"ID:{obj_id}",
                    (cx - 18, cy),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2,
                )

    ok, buf = cv2.imencode(".png", rendered_bgr)
    if not ok:
        raise RuntimeError("PNG encode failed")
    return base64.b64encode(buf.tobytes()).decode("ascii")


@dataclass
class SessionState:
    frame_id: str | None = None
    frame: np.ndarray | None = None            # Current active RGB frame (H, W, 3) uint8
    video_path: str | None = None              # OS temp path for uploaded video
    output_video_path: str | None = None       # OS temp path for tracked MP4 output
    writer: cv2.VideoWriter | None = None      # Persistent VideoWriter across Stop/Resume
    writer_lock: threading.Lock = field(default_factory=threading.Lock)
    current_frame_idx: int = 0                 # Last tracked frame index (for stop/resume)
    # GDINO temporary boxes: tid -> [x0, y0, x1, y1]
    gdino_boxes: dict[int, list[int]] = field(default_factory=dict)
    # Pre-tracking SAM masks: stored in list, exposed strictly as 1-indexed IDs (1..N)
    masks: list[np.ndarray] = field(default_factory=list)
    # DeAOT tracking state
    tracker_initialized: bool = False
    last_label_mask: np.ndarray | None = None  # 1-indexed (H, W) uint8 from last tracked frame
    curr_obj_num: int = 0                      # Highest ID registered/staged
    committed_obj_num: int = 0                 # Highest ID already committed to DeAOT
    deleted_ids: set[int] = field(default_factory=set)  # Committed IDs muted in DeAOT
    has_new_objects: bool = False              # True when new masks were added after stopping
    stop_event: threading.Event = field(default_factory=threading.Event)


session = SessionState()
models: dict = {
    "segmentor": None,
    "detector": None,
    "tracker": None,  # Strictly lazy-loaded ONLY when tracking starts
}


def _safe_remove(path: str | None):
    if path and os.path.exists(path):
        try:
            os.remove(path)
        except OSError:
            pass


def close_writer():
    with session.writer_lock:
        if session.writer is not None:
            session.writer.release()
            session.writer = None


def cleanup_temp_files(include_input: bool = False):
    close_writer()
    _safe_remove(session.output_video_path)
    session.output_video_path = None
    if include_input:
        _safe_remove(session.video_path)
        session.video_path = None


def get_tracker():
    """Lazy-load DeAOT only when the user actually clicks Track."""
    if models["tracker"] is None:
        from inference.deaot_tracker import Tracker
        models["tracker"] = Tracker(deaot_args)
    return models["tracker"]


def get_remaining_slots() -> int:
    current_count = session.curr_obj_num if session.tracker_initialized else len(session.masks)
    remaining = MAX_OBJECTS - current_count
    if remaining <= 0:
        raise HTTPException(
            status_code=400,
            detail=f"Max {MAX_OBJECTS} objects reached. Delete an uncommitted mask or restart.",
        )
    return remaining


def build_label_mask(masks: list[np.ndarray], device: str) -> torch.Tensor:
    """Convert list of binary masks -> 1-indexed 2D label tensor (0=bg, 1..N=objects)."""
    h, w = masks[0].shape
    label_mask = np.zeros((h, w), dtype=np.uint8)
    for idx, m in enumerate(masks):
        label_mask[m > 0] = idx + 1
    return torch.as_tensor(label_mask, dtype=torch.uint8, device=device)


def append_new_masks_to_label_mask(
    base_label_mask: np.ndarray,
    new_masks: list[np.ndarray],
    start_id: int,
) -> tuple[np.ndarray, int]:
    """Keep existing DeAOT object IDs intact and paint new masks at start_id+1, start_id+2..."""
    merged = base_label_mask.copy()
    next_id = start_id
    for m in new_masks:
        mask_bool = m > 0
        if not np.any(mask_bool):
            continue
        next_id += 1
        merged[mask_bool] = next_id
    return merged, next_id


def require_frame() -> np.ndarray:
    if session.frame is None:
        raise HTTPException(
            status_code=400,
            detail="No frame loaded. Call POST /video first.",
        )
    return session.frame


@asynccontextmanager
async def lifespan(app: FastAPI):
    models["segmentor"] = Segmentor(sam_args)
    models["detector"] = Detector(dino_args)
    # NOTE: DeAOT tracker is intentionally NOT loaded here.
    yield
    cleanup_temp_files(include_input=True)
    models.clear()


app = FastAPI(title="SAM + GroundingDINO + DeAOT Research API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).resolve().parent.parent / "UI"


@app.get("/")
def serve_html():
    return FileResponse(BASE_DIR / "index.html")


@app.get("/style.css")
def serve_css():
    return FileResponse(BASE_DIR / "style.css")


@app.get("/app.js")
def serve_js():
    return FileResponse(BASE_DIR / "app.js")


# ---------------------------------------------------------
# 1. VIDEO INPUT (OS TEMP DIR - ZERO REPO CLUTTER)
# ---------------------------------------------------------
@app.post("/video")
async def upload_video(file: UploadFile = File(...)):
    """Save video to OS temp dir and automatically load its first frame into session.frame."""
    cleanup_temp_files(include_input=True)

    ext = Path(file.filename or "input.mp4").suffix or ".mp4"
    fd, temp_path = tempfile.mkstemp(prefix="sat_input_", suffix=ext)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(await file.read())
    except Exception:
        _safe_remove(temp_path)
        raise

    cap = cv2.VideoCapture(temp_path)
    if not cap.isOpened():
        cap.release()
        _safe_remove(temp_path)
        raise HTTPException(status_code=400, detail="Could not open uploaded video")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ret, bgr = cap.read()
    cap.release()

    if not ret:
        _safe_remove(temp_path)
        raise HTTPException(status_code=400, detail="Could not read first frame from video")

    session.video_path = temp_path
    session.frame_id = uuid4().hex[:8]
    session.frame = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    session.current_frame_idx = 0
    session.gdino_boxes.clear()
    session.masks.clear()
    session.tracker_initialized = False
    session.last_label_mask = None
    session.curr_obj_num = 0
    session.committed_obj_num = 0
    session.deleted_ids.clear()
    session.has_new_objects = False

    return {
        "frame_id": session.frame_id,
        "fps": fps,
        "total_frames": total_frames,
        "height": int(session.frame.shape[0]),
        "width": int(session.frame.shape[1]),
        "preview_b64": encode_overlay_b64(session.frame, show_labels=True),
    }


# ---------------------------------------------------------
# 2. INDIRECT METHOD: GROUNDING DINO (TIDs)
# ---------------------------------------------------------
@app.post("/detect/gdino")
def detect_gdino(req: GdinoRequest):
    frame = require_frame()
    boxes = models["detector"].detect(
        origin_frame=frame,
        grounding_caption=req.caption,
        box_threshold=req.box_threshold,
        text_threshold=req.text_threshold,
        max_objects=req.max_objects,
        iou_threshold=req.iou_threshold,
    )
    session.gdino_boxes = {tid: box.tolist() for tid, box in enumerate(boxes, start=1)}

    return {
        "frame_id": session.frame_id,
        "boxes": session.gdino_boxes,
        "box_count": len(session.gdino_boxes),
        "preview_b64": encode_overlay_b64(frame, boxes=session.gdino_boxes, show_labels=True),
    }


@app.delete("/detect/gdino/{tid}")
def delete_gdino_box(tid: int):
    frame = require_frame()
    if tid not in session.gdino_boxes:
        raise HTTPException(status_code=404, detail=f"TID {tid} not found")

    del session.gdino_boxes[tid]

    return {
        "frame_id": session.frame_id,
        "boxes": session.gdino_boxes,
        "box_count": len(session.gdino_boxes),
        "preview_b64": encode_overlay_b64(frame, boxes=session.gdino_boxes, show_labels=True),
    }


# ---------------------------------------------------------
# 3. DIRECT METHOD (OR AFTER GDINO): SAM -> 1-INDEXED IDs
# ---------------------------------------------------------
@app.post("/segment/sam/points")
def sam_points(req: SamPointsRequest):
    frame = require_frame()
    device = sam_args["device"]
    remaining = get_remaining_slots()

    coords_groups = req.coords_groups[:remaining]
    modes_groups = req.modes_groups[:remaining]

    masks = models["segmentor"].segment_points_multi(
        origin_frame=frame,
        coords_groups=coords_groups,
        modes_groups=modes_groups,
    )
    np_masks = [m.cpu().numpy() for m in masks if torch.any(m)]

    if session.tracker_initialized and session.last_label_mask is not None:
        merged, new_obj_num = append_new_masks_to_label_mask(
            session.last_label_mask, np_masks, session.curr_obj_num
        )
        session.last_label_mask = merged
        session.curr_obj_num = new_obj_num
        session.has_new_objects = True

        active_ids = [
            i for i in range(1, session.curr_obj_num + 1) if i not in session.deleted_ids
        ]
        return {
            "frame_id": session.frame_id,
            "object_ids": active_ids,
            "mask_count": len(active_ids),
            "preview_b64": render_masks_with_labels(
                frame, merged, active_ids, device, show_labels=True
            ),
        }

    session.masks.extend(np_masks)
    obj_ids = list(range(1, len(session.masks) + 1))
    label_mask_np = build_label_mask(session.masks, device).cpu().numpy()
    return {
        "frame_id": session.frame_id,
        "object_ids": obj_ids,
        "mask_count": len(session.masks),
        "preview_b64": render_masks_with_labels(
            frame, label_mask_np, obj_ids, device, show_labels=True
        ),
    }


@app.post("/segment/sam/boxes")
def sam_boxes(req: SamBoxesRequest):
    frame = require_frame()
    device = sam_args["device"]
    remaining = get_remaining_slots()

    target_boxes = (
        req.boxes
        if req.boxes is not None
        else list(session.gdino_boxes.values())
    )
    if not target_boxes:
        raise HTTPException(
            status_code=400,
            detail="No boxes provided and no GroundingDINO TID boxes available.",
        )

    target_boxes = target_boxes[:remaining]

    np_masks = [
        m.cpu().numpy()
        for bbox in target_boxes
        if torch.any(m := models["segmentor"].segment_box(origin_frame=frame, bbox=bbox))
    ]

    if session.tracker_initialized and session.last_label_mask is not None:
        merged, new_obj_num = append_new_masks_to_label_mask(
            session.last_label_mask, np_masks, session.curr_obj_num
        )
        session.last_label_mask = merged
        session.curr_obj_num = new_obj_num
        session.has_new_objects = True

        active_ids = [
            i for i in range(1, session.curr_obj_num + 1) if i not in session.deleted_ids
        ]
        return {
            "frame_id": session.frame_id,
            "object_ids": active_ids,
            "mask_count": len(active_ids),
            "preview_b64": render_masks_with_labels(
                frame, merged, active_ids, device, show_labels=True
            ),
        }

    session.masks.extend(np_masks)
    obj_ids = list(range(1, len(session.masks) + 1))
    label_mask_np = build_label_mask(session.masks, device).cpu().numpy()
    return {
        "frame_id": session.frame_id,
        "object_ids": obj_ids,
        "mask_count": len(session.masks),
        "preview_b64": render_masks_with_labels(
            frame, label_mask_np, obj_ids, device, show_labels=True
        ),
    }


@app.delete("/masks/{mask_id}")
def delete_mask(mask_id: int):
    """Delete a mask by its 1-indexed ID (0 is strictly background)."""
    frame = require_frame()
    device = sam_args["device"]

    # Case 1: Pre-tracking (tracker not initialized)
    if not session.tracker_initialized:
        if mask_id < 1 or mask_id > len(session.masks):
            raise HTTPException(
                status_code=404,
                detail=f"Mask ID {mask_id} not found (valid: 1..{len(session.masks)})",
            )
        session.masks.pop(mask_id - 1)
        obj_ids = list(range(1, len(session.masks) + 1))
        if not session.masks:
            preview_b64 = encode_overlay_b64(frame, show_labels=True)
        else:
            label_mask_np = build_label_mask(session.masks, device).cpu().numpy()
            preview_b64 = render_masks_with_labels(
                frame, label_mask_np, obj_ids, device, show_labels=True
            )
        return {
            "frame_id": session.frame_id,
            "object_ids": obj_ids,
            "mask_count": len(session.masks),
            "preview_b64": preview_b64,
        }

    # Case 2: Tracking initialized — validate ID
    if session.last_label_mask is None or mask_id < 1 or mask_id > session.curr_obj_num:
        raise HTTPException(
            status_code=404,
            detail=f"Mask ID {mask_id} not found (valid: 1..{session.curr_obj_num})",
        )

    if mask_id > session.committed_obj_num:
        # Uncommitted staged mask added while paused -> true delete & free the slot
        m = session.last_label_mask
        m[m == mask_id] = 0
        m[m > mask_id] -= 1
        session.curr_obj_num -= 1
        if session.curr_obj_num == session.committed_obj_num:
            session.has_new_objects = False
    else:
        # Already committed to DeAOT -> mute via deleted_ids (slot burned)
        get_tracker().delete_object(mask_id)
        session.deleted_ids.add(mask_id)
        session.last_label_mask[session.last_label_mask == mask_id] = 0

    active_ids = [
        i for i in range(1, session.curr_obj_num + 1) if i not in session.deleted_ids
    ]
    preview_b64 = render_masks_with_labels(
        frame, session.last_label_mask, active_ids, device, show_labels=True
    )
    return {
        "frame_id": session.frame_id,
        "object_ids": active_ids,
        "mask_count": len(active_ids),
        "preview_b64": preview_b64,
    }


# ---------------------------------------------------------
# 4. DeAOT TRACKING (LAZY-LOADED, GPU-NATIVE RENDER, OS TEMP MP4)
# ---------------------------------------------------------
@app.post("/track/stream")
def track_video_stream(req: TrackRequest):
    if not session.video_path or not os.path.exists(session.video_path):
        raise HTTPException(status_code=400, detail="No video uploaded. Call POST /video first.")

    frame = require_frame()
    device = sam_args["device"]
    tracker = get_tracker()

    frame_tensor = torch.from_numpy(frame).to(device, non_blocking=True)

    if session.tracker_initialized and session.has_new_objects:
        if session.last_label_mask is None:
            raise HTTPException(status_code=400, detail="No base label mask found.")
        label_mask = torch.as_tensor(session.last_label_mask, dtype=torch.uint8, device=device)
        obj_num = session.curr_obj_num
        tracker.add_objects(label_mask, obj_num, req.start_frame)
        session.committed_obj_num = obj_num
        session.has_new_objects = False
    elif session.tracker_initialized:
        if session.last_label_mask is None:
            raise HTTPException(status_code=400, detail="No base label mask found.")
        label_mask = torch.as_tensor(session.last_label_mask, dtype=torch.uint8, device=device)
    else:
        if not session.masks:
            raise HTTPException(status_code=400, detail="No masks available. Run SAM before tracking.")
        label_mask = build_label_mask(session.masks, device)
        obj_num = int(torch.max(label_mask).item())
        tracker.initialize(frame_tensor, label_mask, obj_num, frame_step=req.start_frame)
        session.tracker_initialized = True
        session.curr_obj_num = obj_num
        session.committed_obj_num = obj_num
        session.has_new_objects = False

    session.stop_event.clear()

    def event_generator():
        cap = cv2.VideoCapture(session.video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or req.fps or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        with session.writer_lock:
            if session.writer is None:
                _safe_remove(session.output_video_path)
                fd, out_path = tempfile.mkstemp(prefix="sat_tracked_", suffix=".mp4")
                os.close(fd)
                session.writer = cv2.VideoWriter(
                    out_path,
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    fps,
                    (width, height),
                )
                session.output_video_path = out_path

        if req.start_frame > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, req.start_frame)

        try:
            idx = 0
            while not session.stop_event.is_set():
                ret, frame_bgr = cap.read()
                if not ret:
                    break

                curr_idx = req.start_frame + idx
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                ft = torch.from_numpy(frame_rgb).to(device, non_blocking=True)

                if idx == 0:
                    pred_mask_t = label_mask
                else:
                    pred_mask = tracker.track_and_update(ft)
                    pred_mask_t = pred_mask.squeeze(0).squeeze(0).to(torch.uint8)

                session.frame = frame_rgb.copy()
                session.current_frame_idx = curr_idx
                pred_mask_np = pred_mask_t.cpu().numpy()
                session.last_label_mask = pred_mask_np

                rendered_rgb = draw_mask(ft, pred_mask_t).cpu().numpy()
                rendered_bgr = cv2.cvtColor(rendered_rgb, cv2.COLOR_RGB2BGR)
                with session.writer_lock:
                    if session.writer is not None:
                        session.writer.write(rendered_bgr)

                ok, buf = cv2.imencode(
                    ".jpg", rendered_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85]
                )
                if not ok:
                    raise RuntimeError("JPEG encode failed")
                b64 = base64.b64encode(buf.tobytes()).decode("ascii")

                active_ids = [
                    i
                    for i in range(1, session.curr_obj_num + 1)
                    if i not in session.deleted_ids
                ]
                payload = {
                    "frame_idx": curr_idx,
                    "object_ids": active_ids,
                    "mime": "image/jpeg",
                    "preview_b64": b64,
                }
                yield f"data: {json.dumps(payload)}\n\n"
                idx += 1

            if not session.stop_event.is_set():
                close_writer()
                black_b64 = None
                if session.frame is not None:
                    black_bgr = np.zeros_like(session.frame)
                    ok, buf = cv2.imencode(
                        ".jpg", black_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85]
                    )
                    if ok:
                        black_b64 = base64.b64encode(buf.tobytes()).decode("ascii")
                yield f"data: {json.dumps({'done': True, 'completed': True, 'stopped_at': session.current_frame_idx, 'mime': 'image/jpeg', 'preview_b64': black_b64})}\n\n"
            else:
                yield f"data: {json.dumps({'done': True, 'completed': False, 'stopped_at': session.current_frame_idx})}\n\n"
        finally:
            cap.release()

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.post("/track/stop")
def stop_tracking():
    session.stop_event.set()
    return {
        "status": "stopping",
        "stopped_at_frame": session.current_frame_idx,
    }


@app.post("/track/restart")
def restart_tracker():
    session.stop_event.set()
    cleanup_temp_files(include_input=False)
    if models["tracker"] is not None:
        models["tracker"].restart()
    session.tracker_initialized = False
    session.last_label_mask = None
    session.curr_obj_num = 0
    session.committed_obj_num = 0
    session.deleted_ids.clear()
    session.has_new_objects = False
    session.masks.clear()
    session.gdino_boxes.clear()
    session.current_frame_idx = 0

    preview_b64 = None
    if session.video_path and os.path.exists(session.video_path):
        cap = cv2.VideoCapture(session.video_path)
        ret, bgr = cap.read()
        cap.release()
        if ret and bgr is not None:
            session.frame = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            preview_b64 = encode_overlay_b64(session.frame, show_labels=True)

    return {
        "status": "restarted",
        "preview_b64": preview_b64,
    }


@app.get("/track/download")
def download_tracked_video():
    session.stop_event.set()
    close_writer()  # Ensure MP4 header/moov atom is flushed before serving
    if not session.output_video_path or not os.path.exists(session.output_video_path):
        raise HTTPException(status_code=404, detail="No tracked video available yet.")
    return FileResponse(
        session.output_video_path,
        media_type="video/mp4",
        filename="tracked_output.mp4",
    )