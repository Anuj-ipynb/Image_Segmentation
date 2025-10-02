from typing import Tuple
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
import torchvision.transforms.functional as TF

from models import (
    get_caption_pipeline,
    get_instance_seg_model,
    get_semantic_seg_model,
    COCO_INSTANCE_CATEGORIES,
    device,
)

# -----------------------------------------------------------------------------
# Font Helper
# -----------------------------------------------------------------------------
_FONT = None

def _font(size: int = 16) -> ImageFont.ImageFont:
    """Load a font (fallback to default if arial.ttf not available)."""
    global _FONT
    if _FONT is None:
        try:
            _FONT = ImageFont.truetype("arial.ttf", size)
        except Exception:
            _FONT = ImageFont.load_default()
    return _FONT


# -----------------------------------------------------------------------------
# Captioning
# -----------------------------------------------------------------------------
@torch.inference_mode()
def run_caption(pil: Image.Image) -> str:
    """Generate a caption for an image using the Hugging Face pipeline."""
    pipe = get_caption_pipeline()
    return pipe(pil)[0]["generated_text"]


# -----------------------------------------------------------------------------
# Instance Segmentation
# -----------------------------------------------------------------------------
@torch.inference_mode()
def run_instance_segmentation(
    pil: Image.Image, score_thresh: float = 0.5
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Run instance segmentation with Mask R-CNN.
    Returns (boxes, labels, scores, masks).
    """
    model = get_instance_seg_model()
    img_tensor = TF.to_tensor(pil).to(device())
    pred = model([img_tensor])[0]

    scores = pred["scores"].detach().cpu().numpy()
    keep = scores >= score_thresh

    boxes = pred["boxes"].detach().cpu().numpy()[keep]
    labels = pred["labels"].detach().cpu().numpy()[keep]
    masks = pred["masks"].detach().cpu().numpy()[keep]  # [N,1,H,W]
    masks = (masks > 0.5).astype(np.uint8)

    return boxes, labels, scores[keep], masks


def _random_color(seed=None) -> Tuple[int, int, int]:
    """Generate a random RGB color."""
    rng = np.random.default_rng(seed)
    return tuple(np.clip(rng.integers(0, 256, size=3), 0, 255))


def render_instance_overlay(
    pil: Image.Image,
    boxes: np.ndarray,
    labels: np.ndarray,
    scores: np.ndarray,
    masks: np.ndarray,
) -> Image.Image:
    """
    Render bounding boxes, labels, and masks onto the image.
    Returns a PIL.Image with overlays.
    """
    out = pil.convert("RGBA")
    W, H = out.size
    draw = ImageDraw.Draw(out, "RGBA")

    for i, box in enumerate(boxes):
        color = _random_color(i)

        # Mask overlay
        mask = masks[i, 0]
        mask_img = Image.fromarray((mask * 255).astype(np.uint8), mode="L")
        colored = Image.new("RGBA", (W, H), (*color, 90))
        out = Image.alpha_composite(out, Image.composite(colored, out, mask_img))

        # Bounding box + label
        x1, y1, x2, y2 = box
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        cls_id = int(labels[i])
        name = (
            COCO_INSTANCE_CATEGORIES[cls_id]
            if cls_id < len(COCO_INSTANCE_CATEGORIES)
            else str(cls_id)
        )
        caption = f"{name} {scores[i]:.2f}"
        draw.text((x1 + 4, max(y1 - 18, 0)), caption, fill=(255, 255, 255), font=_font())

    return out.convert("RGB")


# -----------------------------------------------------------------------------
# Semantic Segmentation
# -----------------------------------------------------------------------------
@torch.inference_mode()
def run_semantic_segmentation(pil: Image.Image) -> np.ndarray:
    """Run semantic segmentation with DeepLabV3. Returns a class map (H,W)."""
    model = get_semantic_seg_model()
    img = TF.to_tensor(pil).to(device())
    out = model(img.unsqueeze(0))["out"][0]  # [C,H,W]
    return out.argmax(0).detach().cpu().numpy().astype(np.uint8)


def render_semantic_overlay(
    pil: Image.Image, segmap: np.ndarray, alpha: float = 0.5
) -> Image.Image:
    """
    Overlay semantic segmentation on the image using a fixed color palette.
    """
    palette = np.array([
        [0, 0, 0],[128, 0, 0],[0, 128, 0],[128, 128, 0],[0, 0, 128],
        [128, 0, 128],[0, 128, 128],[128, 128, 128],[64, 0, 0],[192, 0, 0],
        [64, 128, 0],[192, 128, 0],[64, 0, 128],[192, 0, 128],[64, 128, 128],
        [192, 128, 128],[0, 64, 0],[128, 64, 0],[0, 192, 0],[128, 192, 0],[0, 64, 128],
    ], dtype=np.uint8)

    seg_rgb = palette[segmap % len(palette)]
    seg_img = Image.fromarray(seg_rgb, mode="RGB").resize(pil.size, Image.NEAREST)

    return Image.blend(pil.convert("RGB"), seg_img, alpha=float(alpha))
