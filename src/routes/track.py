import base64
import json
import os
import tempfile

import cv2
import numpy as np
import torch
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, StreamingResponse

from src.config import sam_args
from src.schemas import TrackRequest
from src.state import (
    build_label_mask,
    cleanup_temp_files,
    close_writer,
    get_slots_used,
    get_tracker,
    models,
    require_frame,
    safe_remove,
    session,
)
from src.render import draw_mask, encode_overlay_b64

router = APIRouter()


@router.post("/track/stream")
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
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        with session.writer_lock:
            if session.writer is None:
                safe_remove(session.output_video_path)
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
                    "slots_used": get_slots_used(),
                    "deleted_ids": sorted(session.deleted_ids),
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


@router.post("/track/stop")
def stop_tracking():
    session.stop_event.set()
    return {
        "status": "stopping",
        "stopped_at_frame": session.current_frame_idx,
    }


@router.post("/track/restart")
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


@router.get("/track/download")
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