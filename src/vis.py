import base64
import cv2
import numpy as np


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