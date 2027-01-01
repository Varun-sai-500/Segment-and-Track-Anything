import threading
from contextlib import nullcontext

import torch
from huggingface_hub import hf_hub_download
from tqdm import tqdm

from inference.deaot_engine import DeAOTEngine, VideoTransform
from inference.deaot_model import DeAOT


def _autocast_context(device: str):
    if device.startswith("cuda"):
        return torch.amp.autocast(device_type="cuda", dtype=torch.float16)
    elif device.startswith("mps"):
        return torch.amp.autocast(device_type="mps", dtype=torch.float16)
    return nullcontext()


class Tracker:
    def __init__(self, deaot_args: dict):
        self.device = torch.device(deaot_args["device"])
        self._device_type = self.device.type
        self.max_obj_num = deaot_args.get("max_obj_num", 10)
        self.max_long_edge = deaot_args.get("max_long_edge", 1040)

        with tqdm(total=3, desc="Loading DeAOT") as pbar:
            pbar.set_postfix_str("downloading/locating checkpoint")
            ckpt_path = hf_hub_download(
                repo_id=deaot_args["repo_id"],
                filename=deaot_args["model_filename"],
            )
            pbar.update(1)

            pbar.set_postfix_str("loading weights")
            self.model = DeAOT(max_obj_num=self.max_obj_num).to(self.device)
            ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=True)
            pbar.update(1)

            pbar.set_postfix_str("building state dict")
            state_dict = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
            state_dict = {k.removeprefix("module."): v for k, v in state_dict.items()}
            self.model.load_state_dict(state_dict, strict=True)
            self.model.eval()
            pbar.update(1)

        self.transform = VideoTransform(
            device=self.device,
            max_long_edge=self.max_long_edge,
        )
        self.engine = DeAOTEngine(
            model=self.model,
            long_term_mem_gap=deaot_args.get("long_term_mem_gap", 9999),
            short_term_mem_skip=deaot_args.get("short_term_mem_skip", 1),
            max_len_long_term=deaot_args.get("max_len_long_term", 9999),
        )
        self._lock = threading.Lock()
        self._orig_size: tuple[int, int] | None = None
        self._last_mask: torch.Tensor | None = None

    def _to_2d_mask(self, mask: torch.Tensor) -> torch.Tensor:
        m = mask.to(self.device).int()
        if m.dim() == 4 and m.shape[:2] == (1, 1):
            m = m.squeeze(0).squeeze(0)
        elif m.dim() == 3 and m.shape[0] == 1:
            m = m.squeeze(0)
        if m.dim() != 2:
            raise ValueError(f"Expected 2D mask (H, W), got shape {tuple(m.shape)}.")
        return m

    @torch.inference_mode()
    def initialize(
        self,
        frame: torch.Tensor,
        mask: torch.Tensor,
        obj_num: int,
        frame_step: int = 0,
    ) -> None:
        with self._lock:
            self._orig_size = tuple(frame.shape[:2])
            mask_2d = self._to_2d_mask(mask)
            if tuple(mask_2d.shape) != self._orig_size:
                raise ValueError(
                    f"Initial mask shape {tuple(mask_2d.shape)} does not match frame size {self._orig_size}."
                )
            img_t, mask_t = self.transform(frame.to(self.device), mask_2d)
            with _autocast_context(self._device_type):
                self.engine.initialize(
                    img_t.unsqueeze(0),
                    mask_t,
                    obj_nums=obj_num,
                    frame_step=frame_step,
                )
            self._last_mask = mask_2d.clone()

    @torch.inference_mode()
    def add_objects(
        self,
        mask: torch.Tensor,
        obj_num: int,
        frame_step: int,
    ) -> None:
        with self._lock:
            new_mask = self._to_2d_mask(mask)
            if self._last_mask is None:
                raise RuntimeError("Tracker is not initialized. Call initialize() first.")
            if new_mask.shape != self._last_mask.shape:
                raise ValueError(
                    f"New mask shape {tuple(new_mask.shape)} does not match tracked mask shape {tuple(self._last_mask.shape)}."
                )
            merged = torch.where(new_mask > 0, new_mask, self._last_mask)

            with _autocast_context(self._device_type):
                self.engine.add_objects(
                    merged.unsqueeze(0),
                    obj_nums=obj_num,
                    frame_step=frame_step,
                )
            self._last_mask = merged.clone()

    def delete_object(self, obj_id: int) -> None:
        with self._lock:
            self.engine.delete_object(obj_id)
            if self._last_mask is not None:
                self._last_mask = torch.where(
                    self._last_mask == obj_id, 0, self._last_mask
                )

    @torch.inference_mode()
    def track_and_update(self, frame: torch.Tensor) -> torch.Tensor:
        with self._lock:
            frame_size = tuple(frame.shape[:2])
            if self._orig_size is None:
                self._orig_size = frame_size
            elif frame_size != self._orig_size:
                raise ValueError(
                    f"Frame size changed from {self._orig_size} to {frame_size} during tracking."
                )

            img_t, _ = self.transform(frame.to(self.device))
            with _autocast_context(self._device_type):
                self.engine.propagate(img_t.unsqueeze(0))
                logits = self.engine.decode_logits(output_size=self._orig_size)
                pred_mask = torch.argmax(logits, dim=1, keepdim=True)  # (1, 1, H, W)
                self.engine.update_memory(pred_mask)
            self._last_mask = pred_mask.squeeze(0).squeeze(0).int()
            return pred_mask

    def restart(self) -> None:
        with self._lock:
            self.engine.reset()
            self._orig_size = None
            self._last_mask = None