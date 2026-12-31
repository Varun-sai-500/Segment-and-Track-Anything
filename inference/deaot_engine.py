from typing import List, Optional, Set, Tuple
import torch
from torch import Tensor
import torch.nn.functional as F

from inference.deaot_model import DeAOT, LSTTOutput, Memory, seq_to_2d

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class VideoTransform:
    """Resizes a single (H, W, 3) frame (and optional mask) to 16k+1 bounds and normalizes the image."""

    def __init__(
        self,
        device: torch.device | str,
        max_long_edge: int = 1040,
        antialias: bool = False,
    ) -> None:
        self.max_long_edge = max_long_edge
        self.antialias = antialias
        self.mean = torch.tensor(IMAGENET_MEAN, device=device).view(3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=device).view(3, 1, 1)

    def _target_size(self, h: int, w: int) -> Tuple[int, int]:
        new_h, new_w = h, w
        long_edge = max(h, w)
        if long_edge > self.max_long_edge:
            scale = self.max_long_edge / long_edge
            new_h = int(h * scale)
            new_w = int(w * scale)

        if (new_h - 1) % 16 != 0:
            new_h = int(round((new_h - 1) / 16) * 16 + 1)
        if (new_w - 1) % 16 != 0:
            new_w = int(round((new_w - 1) / 16) * 16 + 1)

        return new_h, new_w

    def __call__(
        self,
        image: Tensor,
        mask: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Optional[Tensor]]:
        h, w = image.shape[:2]
        new_h, new_w = self._target_size(h, w)

        img_t = image.permute(2, 0, 1).unsqueeze(0).float()

        if new_h != h or new_w != w:
            img_t = F.interpolate(
                img_t,
                size=(new_h, new_w),
                mode="bicubic",
                align_corners=False,
                antialias=self.antialias,
            ).clamp(0.0, 255.0)

        img_t = img_t.squeeze(0)
        img_t = (img_t / 255.0 - self.mean) / self.std

        if mask is not None:
            mask = mask.unsqueeze(0).int()
            if tuple(mask.shape[-2:]) != (new_h, new_w):
                mask = F.interpolate(
                    mask.unsqueeze(0).float(),
                    size=(new_h, new_w),
                    mode="nearest",
                ).squeeze(0).int()

        return img_t, mask


def one_hot_mask(mask: Tensor, cls_num: int) -> Tensor:
    if mask.dim() == 2:
        mask = mask.unsqueeze(0).unsqueeze(0)
    elif mask.dim() == 3:
        mask = mask.unsqueeze(1)
    elif mask.dim() != 4:
        raise ValueError(f"Expected 2D, 3D, or 4D mask, got shape {tuple(mask.shape)}")

    indices = torch.arange(cls_num + 1, device=mask.device).view(1, -1, 1, 1)
    return (mask == indices).float()


class DeAOTEngine:
    def __init__(
        self,
        model: DeAOT,
        long_term_mem_gap: int = 9999,
        short_term_mem_skip: int = 1,
        max_len_long_term: int = 9999,
    ):
        if short_term_mem_skip < 1:
            raise ValueError(f"short_term_mem_skip must be >= 1, got {short_term_mem_skip}.")
        if max_len_long_term < 1:
            raise ValueError(f"max_len_long_term must be >= 1, got {max_len_long_term}.")

        self.model = model
        self.max_obj_num = model.max_obj_num
        self.long_term_mem_gap = long_term_mem_gap
        self.short_term_mem_skip = short_term_mem_skip
        self.max_len_long_term = max_len_long_term

        self.reset()

    # ------------------------------------------------------------------
    # State & Lifecycle
    # ------------------------------------------------------------------

    @property
    def is_initialized(self) -> bool:
        return self.obj_nums is not None

    def reset(self) -> None:
        self.frame_step: int = 0
        self.last_mem_step: int = -1
        self.obj_nums: Optional[int] = None
        self.deleted_ids: Set[int] = set()

        self.input_size_2d: Optional[Tuple[int, int]] = None
        self.enc_size_2d: Optional[Tuple[int, int]] = None

        self.long_term_memories: Optional[Tuple[Memory, ...]] = None
        self.short_term_memories_list: List[Tuple[Memory, ...]] = []

        self._curr_enc_embs: Optional[Tuple[Tensor, Tensor, Tensor, Tensor]] = None
        self._curr_lstt_output: Optional[LSTTOutput] = None

    def _require_initialized(self) -> None:
        if not self.is_initialized:
            raise RuntimeError("Engine is not initialized. Call initialize() first.")

    def _validate_obj_nums(self, obj_nums: int) -> int:
        obj_nums = int(obj_nums)
        if not (1 <= obj_nums <= self.max_obj_num):
            raise ValueError(
                f"obj_nums must be between 1 and {self.max_obj_num}, got {obj_nums}."
            )
        return obj_nums

    def _validate_mask(self, mask: Tensor) -> None:
        if not isinstance(mask, Tensor) or mask.numel() == 0:
            raise ValueError("mask must be a non-empty torch.Tensor.")
        max_label = int(mask.max().item())
        min_label = int(mask.min().item())
        if min_label < 0:
            raise ValueError("mask contains negative object IDs.")
        if max_label > self.max_obj_num:
            raise ValueError(
                f"mask contains object ID {max_label}, max allowed is {self.max_obj_num}."
            )

    def _align_mask(self, mask: Tensor) -> Tensor:
        if mask.dim() == 2:
            mask = mask.unsqueeze(0).unsqueeze(0)
        elif mask.dim() == 3:
            mask = mask.unsqueeze(1)
        elif mask.dim() != 4:
            raise ValueError(f"Expected 2D, 3D, or 4D mask, got shape {tuple(mask.shape)}")

        if self.input_size_2d is not None and tuple(mask.shape[-2:]) != tuple(self.input_size_2d):
            mask = F.interpolate(
                mask.float(),
                size=self.input_size_2d,
                mode="nearest",
            )
        return mask.int()

    # ------------------------------------------------------------------
    # Reference Registration & Object Deletion
    # ------------------------------------------------------------------

    def _register_reference(
        self,
        enc_embs: Tuple[Tensor, Tensor, Tensor, Tensor],
        mask: Tensor,
        obj_nums: int,
        frame_step: int,
    ) -> None:
        self._validate_mask(mask)
        self.obj_nums = self._validate_obj_nums(obj_nums)
        self.frame_step = frame_step

        mask = self._align_mask(mask)
        curr_id_emb = self.model.get_id_emb(one_hot_mask(mask, self.max_obj_num))
        lstt_out = self.model.lstt_forward(
            enc_embs,
            long_term_memories=None,
            short_term_memories=None,
            curr_id_emb=curr_id_emb,
            size_2d=self.enc_size_2d,
        )

        self._curr_enc_embs = enc_embs
        self._curr_lstt_output = lstt_out

        if self.long_term_memories is None:
            self.long_term_memories = lstt_out.long_memories
        else:
            self._append_long_term_memory(lstt_out.long_memories)

        self.short_term_memories_list = [lstt_out.short_memories]
        self.last_mem_step = self.frame_step

    @torch.no_grad()
    def initialize(
        self,
        img: Tensor,
        mask: Tensor,
        obj_nums: int,
        frame_step: int = 0,
    ) -> None:
        self.reset()
        enc_embs = self.model.encode_image(img)
        self.input_size_2d = tuple(img.shape[-2:])
        self.enc_size_2d = tuple(enc_embs[-1].shape[-2:])
        self._register_reference(enc_embs, mask, obj_nums, frame_step)

    @torch.no_grad()
    def add_objects(
        self,
        mask: Tensor,
        obj_nums: int,
        frame_step: int,
    ) -> None:
        """
        Register new objects on the current frame.
        `mask` MUST contain all existing tracked objects plus the new ones;
        omitting an existing ID teaches the model it became background.
        """
        self._require_initialized()
        obj_nums = self._validate_obj_nums(obj_nums)
        if obj_nums <= self.obj_nums:
            raise ValueError(
                f"obj_nums must increase: current={self.obj_nums}, new={obj_nums}."
            )
        if self._curr_enc_embs is None:
            raise RuntimeError("No current frame embeddings available.")

        self._register_reference(self._curr_enc_embs, mask, obj_nums, frame_step)

    def delete_object(self, obj_id: int) -> None:
        self._require_initialized()
        obj_id = int(obj_id)
        if not (1 <= obj_id <= self.obj_nums):
            raise ValueError(f"obj_id must be between 1 and {self.obj_nums}, got {obj_id}.")
        self.deleted_ids.add(obj_id)

    # ------------------------------------------------------------------
    # Tracking & Decoding
    # ------------------------------------------------------------------

    @property
    def _short_term_memories(self) -> Optional[Tuple[Memory, ...]]:
        return self.short_term_memories_list[0] if self.short_term_memories_list else None

    @torch.no_grad()
    def propagate(self, img: Tensor) -> None:
        self._require_initialized()
        self.frame_step += 1

        enc_embs = self.model.encode_image(img)
        self._curr_enc_embs = enc_embs
        self._curr_lstt_output = self.model.lstt_forward(
            enc_embs,
            long_term_memories=self.long_term_memories,
            short_term_memories=self._short_term_memories,
            size_2d=self.enc_size_2d,
        )

    @torch.no_grad()
    def decode_logits(self, output_size: Optional[Tuple[int, int]] = None) -> Tensor:
        self._require_initialized()
        if self._curr_lstt_output is None or self._curr_enc_embs is None:
            raise RuntimeError("No propagated frame available to decode.")

        logits = self.model.decode_id_logits(
            self._curr_lstt_output.embeddings,
            self._curr_enc_embs,
        )
        neg_inf = -1e10 if logits.dtype == torch.float32 else -1e4
        logits[:, self.obj_nums + 1 :] = neg_inf
        for obj_id in self.deleted_ids:
            logits[:, obj_id] = neg_inf

        if output_size is not None and tuple(logits.shape[-2:]) != tuple(output_size):
            logits = F.interpolate(
                logits, size=output_size, mode="bilinear", align_corners=True
            )
        return logits

    # ------------------------------------------------------------------
    # Memory Management
    # ------------------------------------------------------------------

    def _append_long_term_memory(self, new_memories: Tuple[Memory, ...]) -> None:
        token_num = new_memories[0].k.shape[0]
        updated = []
        for new_mem, old_mem in zip(new_memories, self.long_term_memories):
            def _cat(new_e: Optional[Tensor], old_e: Optional[Tensor]) -> Optional[Tensor]:
                if new_e is None or old_e is None:
                    return None
                if old_e.shape[0] >= self.max_len_long_term * token_num:
                    if self.max_len_long_term == 1:
                        return new_e
                    # Always preserve the original reference at the tail;
                    # drop the oldest predicted memory right in front of it.
                    ref_e = old_e[-token_num:]
                    keep_pred = max(0, self.max_len_long_term - 2) * token_num
                    pred_e = old_e[:keep_pred]
                    old_e = torch.cat([pred_e, ref_e], dim=0)
                return torch.cat([new_e, old_e], dim=0)

            updated.append(
                Memory(
                    k=_cat(new_mem.k, old_mem.k),
                    v=_cat(new_mem.v, old_mem.v),
                    id_v=_cat(new_mem.id_v, old_mem.id_v),
                )
            )
        self.long_term_memories = tuple(updated)

    @torch.no_grad()
    def update_memory(
        self,
        curr_mask: Tensor,
        skip_long_term_update: bool = False,
    ) -> None:
        self._require_initialized()
        if self._curr_lstt_output is None:
            raise RuntimeError("No current LSTT output available.")

        curr_mask = self._align_mask(curr_mask)
        curr_id_emb = self.model.get_id_emb(one_hot_mask(curr_mask, self.max_obj_num))
        fused_layers = self.model.fuse_memory_ids(
            self._curr_lstt_output.curr_memories, curr_id_emb
        )

        memories_2d = tuple(
            Memory(
                k=seq_to_2d(mem.k, self.enc_size_2d),
                v=seq_to_2d(mem.v, self.enc_size_2d),
                id_v=seq_to_2d(mem.id_v, self.enc_size_2d),
            )
            for mem in fused_layers
        )

        self.short_term_memories_list.append(memories_2d)
        self.short_term_memories_list = self.short_term_memories_list[-self.short_term_mem_skip :]

        if (
            not skip_long_term_update
            and self.frame_step - self.last_mem_step >= self.long_term_mem_gap
        ):
            self._append_long_term_memory(fused_layers)
            self.last_mem_step = self.frame_step