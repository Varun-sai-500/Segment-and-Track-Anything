import os
import threading
from dataclasses import dataclass, field

import cv2
import numpy as np
import torch
from fastapi import HTTPException

from src.config import deaot_args

MAX_OBJECTS = 10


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


def safe_remove(path: str | None):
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
    safe_remove(session.output_video_path)
    session.output_video_path = None
    if include_input:
        safe_remove(session.video_path)
        session.video_path = None


def get_tracker():
    """Lazy-load DeAOT only when the user actually clicks Track."""
    if models["tracker"] is None:
        from inference.deaot_tracker import Tracker
        models["tracker"] = Tracker(deaot_args)
    return models["tracker"]


def get_slots_used() -> int:
    return session.curr_obj_num if session.tracker_initialized else len(session.masks)


def get_remaining_slots() -> int:
    remaining = MAX_OBJECTS - get_slots_used()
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