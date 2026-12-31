import base64

import cv2
import numpy as np
import torch
import torch.nn.functional as F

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


def encode_overlay_b64(
    frame: np.ndarray,
    boxes: dict[int, list[int]] | None = None,
    show_labels: bool = True,
) -> str:
    vis_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    if boxes:
        for tid, (x0, y0, x1, y1) in boxes.items():
            x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)
            cv2.rectangle(vis_bgr, (x0, y0), (x1, y1), (0, 255, 0), 2)
            if show_labels:
                cv2.putText(
                    vis_bgr,
                    f"TID:{tid}",
                    (x0, max(y0 - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                )

    ok, buf = cv2.imencode(".png", vis_bgr)
    if not ok:
        raise RuntimeError("PNG encode failed")
    return base64.b64encode(buf.tobytes()).decode("ascii")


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