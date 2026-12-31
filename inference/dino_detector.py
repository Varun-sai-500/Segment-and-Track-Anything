from contextlib import nullcontext
import torch
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor


def _autocast_context(device):
    if device.startswith("cuda"):
        return torch.amp.autocast(device_type="cuda", dtype=torch.float16)
    elif device.startswith("mps"):
        return torch.amp.autocast(device_type="mps", dtype=torch.float16)
    return nullcontext()


def _nms(boxes, scores, iou_threshold):
    order = scores.argsort(descending=True)
    x1, y1, x2, y2 = boxes.unbind(dim=1)
    areas = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)

    keep = []
    while order.numel() > 0:
        i = order[0]
        keep.append(i)
        if order.numel() == 1:
            break

        rest = order[1:]
        xx1 = torch.maximum(x1[i], x1[rest])
        yy1 = torch.maximum(y1[i], y1[rest])
        xx2 = torch.minimum(x2[i], x2[rest])
        yy2 = torch.minimum(y2[i], y2[rest])

        inter = (xx2 - xx1).clamp(min=0) * (yy2 - yy1).clamp(min=0)
        iou = inter / (areas[i] + areas[rest] - inter + 1e-6)
        order = rest[iou <= iou_threshold]

    return torch.stack(keep)


class Detector:
    def __init__(self, dino_args):
        self.device = dino_args["device"]
        self.model_id = dino_args["model_id"]

        self.processor = None
        self.model = None

    def _load_model(self):
        if self.model is None:
            print(f"Loading GroundingDINO model: {self.model_id}")

            self.processor = AutoProcessor.from_pretrained(self.model_id)
            self.model = (
                AutoModelForZeroShotObjectDetection
                .from_pretrained(self.model_id)
                .to(self.device)
            )
            self.model.eval()

    @staticmethod
    def normalize_caption(text: str):
        parts = [
            part.strip().lower()
            for part in text.split(".")
            if part.strip()
        ]
        return ". ".join(parts) + "."

    @torch.inference_mode()
    def detect(
        self,
        origin_frame,
        grounding_caption,
        box_threshold=0.35,
        text_threshold=0.25,
        max_objects=10,
        iou_threshold=0.5,
    ):
        self._load_model()

        grounding_caption = self.normalize_caption(grounding_caption)

        inputs = self.processor(
            images=origin_frame,
            text=grounding_caption,
            return_tensors="pt",
        ).to(self.device)

        with _autocast_context(self.device):
            outputs = self.model(**inputs)

        results = (
            self.processor
            .post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                threshold=box_threshold,
                text_threshold=text_threshold,
                target_sizes=[origin_frame.shape[:2]],
            )[0]
        )

        scores = results["scores"]
        boxes = results["boxes"]

        if scores.numel() == 0:
            return boxes.to(dtype=torch.int32, device="cpu").numpy()

        keep = _nms(boxes, scores, iou_threshold)
        if max_objects is not None:
            keep = keep[:max_objects]

        return boxes[keep].to(dtype=torch.int32, device="cpu").numpy()
