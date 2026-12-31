import os
import tempfile
from pathlib import Path
from uuid import uuid4

import cv2
from fastapi import APIRouter, File, HTTPException, UploadFile

from src.schemas import GdinoRequest
from src.state import cleanup_temp_files, models, require_frame, safe_remove, session
from src.render import encode_overlay_b64

router = APIRouter()


@router.post("/video")
async def upload_video(file: UploadFile = File(...)):
    """Save video to OS temp dir and automatically load its first frame into session.frame."""
    cleanup_temp_files(include_input=True)

    ext = Path(file.filename or "input.mp4").suffix or ".mp4"
    fd, temp_path = tempfile.mkstemp(prefix="sat_input_", suffix=ext)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(await file.read())
    except Exception:
        safe_remove(temp_path)
        raise

    cap = cv2.VideoCapture(temp_path)
    if not cap.isOpened():
        cap.release()
        safe_remove(temp_path)
        raise HTTPException(status_code=400, detail="Could not open uploaded video")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ret, bgr = cap.read()
    cap.release()

    if not ret:
        safe_remove(temp_path)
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


@router.post("/detect/gdino")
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


@router.delete("/detect/gdino/{tid}")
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