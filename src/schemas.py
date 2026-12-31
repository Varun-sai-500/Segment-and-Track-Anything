from pydantic import BaseModel, Field

class SamPointsRequest(BaseModel):
    coords_groups: list[list[list[float]]]
    modes_groups: list[list[int]]

class SamBoxesRequest(BaseModel):
    # Direct mode: pass explicit boxes [[x0, y0, x1, y1], ...]
    # Indirect mode (after GDINO): leave as None / omit to use remaining GDINO TID boxes
    boxes: list[list[float]] | None = None

class GdinoRequest(BaseModel):
    caption: str = Field(..., examples=["person. dog. red car"])
    box_threshold: float = 0.35
    text_threshold: float = 0.25
    max_objects: int = 10
    iou_threshold: float = 0.5

class TrackRequest(BaseModel):
    start_frame: int = 0
    fps: float = 30.0
    add_objects_mode: bool = False  # True when stopped mid-video and adding new masks