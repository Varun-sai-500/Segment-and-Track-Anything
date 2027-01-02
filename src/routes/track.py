import base64
import json
import os
import queue
import tempfile
import threading
import time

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

JPEG_QUALITY = 80          # preview only, does not affect the saved MP4
DECODE_BUFFER = 4          # frames decoded ahead of the tracker
WRITE_BUFFER = 8           # frames waiting to be written to the MP4
CLIENT_STALL_TIMEOUT = 30  # seconds without the client reading before giving up
PREVIEW_EVERY = 5          # send a preview every N frames (last frame is always sent)

# Set when no tracking pipeline is running.
_idle = threading.Event()
_idle.set()


def _stop_and_wait():
    """Ask a running pipeline to stop and wait until it has flushed its frames."""
    session.stop_event.set()
    if not _idle.wait(timeout=30):
        raise HTTPException(status_code=409, detail="Tracker is still stopping. Try again.")


def _put(q, item, abort):
    """Blocking put that gives up once `abort` is set."""
    while not abort.is_set():
        try:
            q.put(item, timeout=0.1)
            return True
        except queue.Full:
            pass
    return False


def _put_sentinel(q, worker):
    """Send None without deadlocking if the worker thread already died."""
    while worker.is_alive():
        try:
            q.put(None, timeout=0.1)
            return
        except queue.Full:
            pass


def _put_latest(q, item):
    """Keep only the newest item. Safe because there is a single producer."""
    try:
        q.get_nowait()
    except queue.Empty:
        pass
    q.put_nowait(item)


def _jpeg_b64(bgr):
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return base64.b64encode(buf).decode("ascii")


def _open_writer():
    cap = cv2.VideoCapture(session.video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cap.release()

    with session.writer_lock:
        if session.writer is None:
            safe_remove(session.output_video_path)
            fd, out_path = tempfile.mkstemp(prefix="sat_tracked_", suffix=".mp4")
            os.close(fd)
            session.writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
            session.output_video_path = out_path


@router.post("/track/stream")
def track_video_stream(req: TrackRequest):
    if not session.video_path or not os.path.exists(session.video_path):
        raise HTTPException(status_code=400, detail="No video uploaded. Call POST /video first.")

    _stop_and_wait()  # never let two pipelines share the tracker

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
        _idle.clear()
        cancel = threading.Event()       # client gone or stalled
        stop_decode = threading.Event()  # tracker loop has exited
        finished = threading.Event()     # pipeline fully flushed
        decoded = queue.Queue(maxsize=DECODE_BUFFER)
        to_write = queue.Queue(maxsize=WRITE_BUFFER)
        preview = queue.Queue(maxsize=1)
        errors = []
        result = {"completed": False}
        last_pull = [time.monotonic()]

        def decode():
            cap = None
            try:
                cap = cv2.VideoCapture(session.video_path)
                if req.start_frame > 0:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, req.start_frame)
                while not stop_decode.is_set():
                    ret, bgr = cap.read()
                    if not ret:
                        break
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    if not _put(decoded, rgb, stop_decode):
                        break
            except Exception as e:
                errors.append(e)
            finally:
                if cap is not None:
                    cap.release()
                _put(decoded, None, stop_decode)

        def write():
            while True:
                rgb = to_write.get()
                if rgb is None:
                    return
                if errors:
                    continue  # keep draining so the tracker never blocks
                try:
                    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                    with session.writer_lock:
                        if session.writer is not None:
                            session.writer.write(bgr)
                except Exception as e:
                    errors.append(e)

        def track():
            decoder = threading.Thread(target=decode, daemon=True)
            writer = threading.Thread(target=write, daemon=True)
            started = []

            def stopping():
                if time.monotonic() - last_pull[0] > CLIENT_STALL_TIMEOUT:
                    cancel.set()
                return session.stop_event.is_set() or cancel.is_set() or bool(errors)

            try:
                _open_writer()
                for t in (decoder, writer):
                    t.start()
                    started.append(t)

                idx = 0
                last = None
                while not stopping():
                    try:
                        frame_rgb = decoded.get(timeout=0.1)
                    except queue.Empty:
                        continue
                    if frame_rgb is None:
                        break

                    curr_idx = req.start_frame + idx
                    ft = torch.from_numpy(frame_rgb).to(device, non_blocking=True)

                    if idx == 0:
                        pred_mask_t = label_mask
                    else:
                        pred_mask = tracker.track_and_update(ft)
                        pred_mask_t = pred_mask.squeeze(0).squeeze(0).to(torch.uint8)

                    pred_mask_np = pred_mask_t.cpu().numpy()
                    rendered_rgb = draw_mask(ft, pred_mask_t).cpu().numpy()

                    session.frame = frame_rgb
                    session.current_frame_idx = curr_idx
                    session.last_label_mask = pred_mask_np

                    if not _put(to_write, rendered_rgb, cancel):
                        break

                    last = (curr_idx, rendered_rgb)
                    if idx % PREVIEW_EVERY == 0:
                        _put_latest(preview, last)

                    idx += 1

                # Always show where we ended, unless that frame was already queued.
                if last is not None and (idx - 1) % PREVIEW_EVERY != 0:
                    _put_latest(preview, last)

                result["completed"] = not stopping()
            except Exception as e:
                errors.append(e)
            finally:
                stop_decode.set()
                try:
                    if writer in started:
                        _put_sentinel(to_write, writer)
                        writer.join()
                    if decoder in started:
                        decoder.join()
                    if result["completed"] and not errors:
                        close_writer()
                except Exception as e:
                    errors.append(e)
                finally:
                    finished.set()
                    _idle.set()

        try:
            threading.Thread(target=track, daemon=True).start()
        except Exception:
            _idle.set()
            raise

        try:
            while True:
                last_pull[0] = time.monotonic()
                try:
                    curr_idx, rendered_rgb = preview.get(timeout=0.05)
                except queue.Empty:
                    if finished.is_set() and preview.empty():
                        break
                    continue

                preview_b64 = _jpeg_b64(cv2.cvtColor(rendered_rgb, cv2.COLOR_RGB2BGR))
                curr_obj_num = session.curr_obj_num
                deleted_ids = set(session.deleted_ids)
                payload = {
                    "frame_idx": curr_idx,
                    "object_ids": [
                        i for i in range(1, curr_obj_num + 1) if i not in deleted_ids
                    ],
                    "slots_used": get_slots_used(),
                    "deleted_ids": sorted(deleted_ids),
                    "mime": "image/jpeg",
                    "preview_b64": preview_b64,
                }
                yield f"data: {json.dumps(payload)}\n\n"

            if errors:
                raise errors[0]

            done = {
                "done": True,
                "completed": result["completed"],
                "stopped_at": session.current_frame_idx,
            }
            if result["completed"]:
                black_b64 = None
                if session.frame is not None:
                    black_b64 = _jpeg_b64(np.zeros_like(session.frame))
                done.update(mime="image/jpeg", preview_b64=black_b64)
            yield f"data: {json.dumps(done)}\n\n"
        finally:
            cancel.set()
            finished.wait(timeout=5)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/track/stop")
def stop_tracking():
    _stop_and_wait()
    return {
        "status": "stopping",
        "stopped_at_frame": session.current_frame_idx,
    }


@router.post("/track/restart")
def restart_tracker():
    _stop_and_wait()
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
    _stop_and_wait()  # all queued frames must be written first
    close_writer()  # Ensure MP4 header/moov atom is flushed before serving
    if not session.output_video_path or not os.path.exists(session.output_video_path):
        raise HTTPException(status_code=404, detail="No tracked video available yet.")
    return FileResponse(
        session.output_video_path,
        media_type="video/mp4",
        filename="tracked_output.mp4",
    )