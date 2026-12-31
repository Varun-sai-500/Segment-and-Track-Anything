import torch
from huggingface_hub import hf_hub_download
from inference.deaot_engine import DeAOTEngine, VideoTransform
from inference.deaot_model import DeAOT


class Tracker:
    def __init__(self, deaot_args: dict):
        self.device = torch.device(deaot_args["device"])
        self.max_obj_num = deaot_args.get("max_obj_num", 10)
        self.max_long_edge = deaot_args.get("max_long_edge", 1040)

        ckpt_path = hf_hub_download(
            repo_id=deaot_args["repo_id"],
            filename=deaot_args["model_filename"],
        )

        self.model = DeAOT(max_obj_num=self.max_obj_num).to(self.device)
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=True)
        state_dict = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
        state_dict = {k.removeprefix("module."): v for k, v in state_dict.items()}
        self.model.load_state_dict(state_dict, strict=True)
        self.model.eval()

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
        self._orig_size: tuple[int, int] | None = None
        self._last_mask: torch.Tensor | None = None

    @torch.inference_mode()
    def initialize(
        self,
        frame: torch.Tensor,
        mask: torch.Tensor,
        obj_num: int,
        frame_step: int = 0,
    ) -> None:
        self._orig_size = tuple(frame.shape[:2])
        img_t, mask_t = self.transform(frame.to(self.device), mask.to(self.device))
        self.engine.initialize(
            img_t.unsqueeze(0),
            mask_t,
            obj_nums=obj_num,
            frame_step=frame_step,
        )
        self._last_mask = mask.to(self.device).int().clone()

    @torch.inference_mode()
    def add_objects(
        self,
        mask: torch.Tensor,
        obj_num: int,
        frame_step: int,
    ) -> None:
        new_mask = mask.to(self.device).int()
        if new_mask.dim() == 4:
            new_mask = new_mask.squeeze(0).squeeze(0)
        elif new_mask.dim() == 3:
            new_mask = new_mask.squeeze(0)

        if self._last_mask is not None and self._last_mask.shape == new_mask.shape:
            merged = torch.where(new_mask > 0, new_mask, self._last_mask)
        else:
            merged = new_mask

        self.engine.add_objects(
            merged.unsqueeze(0),
            obj_nums=obj_num,
            frame_step=frame_step,
        )
        self._last_mask = merged.clone()

    def delete_object(self, obj_id: int) -> None:
        self.engine.delete_object(obj_id)

    @torch.inference_mode()
    def track_and_update(self, frame: torch.Tensor) -> torch.Tensor:
        frame_size = tuple(frame.shape[:2])
        if self._orig_size is None:
            self._orig_size = frame_size
        elif frame_size != self._orig_size:
            raise ValueError(
                f"Frame size changed from {self._orig_size} to {frame_size} during tracking."
            )

        img_t, _ = self.transform(frame.to(self.device))
        self.engine.propagate(img_t.unsqueeze(0))

        logits = self.engine.decode_logits(output_size=self._orig_size)
        pred_mask = torch.argmax(logits, dim=1, keepdim=True)  # (1, 1, H, W)
        self.engine.update_memory(pred_mask)
        self._last_mask = pred_mask.squeeze(0).squeeze(0).int()
        return pred_mask

    def restart(self) -> None:
        self.engine.reset()
        self._orig_size = None
        self._last_mask = None