import torch
from fastapi import APIRouter, HTTPException

from src.config import sam_args
from src.schemas import SamBoxesRequest, SamPointsRequest
from src.state import (
    append_new_masks_to_label_mask,
    build_label_mask,
    get_remaining_slots,
    get_slots_used,
    get_tracker,
    models,
    require_frame,
    session,
)
from src.render import encode_overlay_b64, render_masks_with_labels

router = APIRouter()


@router.post("/segment/sam/points")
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
            "slots_used": get_slots_used(),
            "deleted_ids": sorted(session.deleted_ids),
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
        "slots_used": get_slots_used(),
        "deleted_ids": sorted(session.deleted_ids),
        "preview_b64": render_masks_with_labels(
            frame, label_mask_np, obj_ids, device, show_labels=True
        ),
    }


@router.post("/segment/sam/boxes")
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
            "slots_used": get_slots_used(),
            "deleted_ids": sorted(session.deleted_ids),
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
        "slots_used": get_slots_used(),
        "deleted_ids": sorted(session.deleted_ids),
        "preview_b64": render_masks_with_labels(
            frame, label_mask_np, obj_ids, device, show_labels=True
        ),
    }


@router.delete("/masks/{mask_id}")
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
            "slots_used": get_slots_used(),
            "deleted_ids": sorted(session.deleted_ids),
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
        "slots_used": get_slots_used(),
        "deleted_ids": sorted(session.deleted_ids),
        "preview_b64": preview_b64,
    }