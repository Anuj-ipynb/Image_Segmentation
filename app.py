import streamlit as st
from PIL import Image
import numpy as np
import io
import base64
import torch
import torchvision.transforms.functional as TF
from transformers import pipeline
import torchvision

# -----------------------------------------------------------------------------
# Model setup (lazy singletons)
# -----------------------------------------------------------------------------
@st.cache_resource
def get_caption_pipeline():
    return pipeline(
        "image-to-text",
        model="nlpconnect/vit-gpt2-image-captioning",
        device=0 if torch.cuda.is_available() else -1,
    )

@st.cache_resource
def get_instance_seg_model():
    model = torchvision.models.detection.maskrcnn_resnet50_fpn(
        weights=torchvision.models.detection.MaskRCNN_ResNet50_FPN_Weights.DEFAULT
    )
    return model.to("cuda" if torch.cuda.is_available() else "cpu").eval()

@st.cache_resource
def get_semantic_seg_model():
    model = torchvision.models.segmentation.deeplabv3_resnet50(
        weights=torchvision.models.segmentation.DeepLabV3_ResNet50_Weights.DEFAULT
    )
    return model.to("cuda" if torch.cuda.is_available() else "cpu").eval()

# -----------------------------------------------------------------------------
# Inference utilities
# -----------------------------------------------------------------------------
@torch.inference_mode()
def run_caption(pil: Image.Image) -> str:
    pipe = get_caption_pipeline()
    return pipe(pil)[0]["generated_text"]

@torch.inference_mode()
def run_instance_segmentation(pil: Image.Image, score_thresh: float = 0.5):
    model = get_instance_seg_model()
    img_tensor = TF.to_tensor(pil).to(next(model.parameters()).device)
    pred = model([img_tensor])[0]
    scores = pred["scores"].detach().cpu().numpy()
    keep = scores >= score_thresh
    return (
        pred["boxes"].detach().cpu().numpy()[keep],
        pred["labels"].detach().cpu().numpy()[keep],
        scores[keep],
        (pred["masks"].detach().cpu().numpy()[keep] > 0.5).astype(np.uint8),
    )

def render_instance_overlay(pil: Image.Image, boxes, labels, scores, masks) -> Image.Image:
    out = pil.convert("RGBA")
    overlay = Image.new("RGBA", pil.size, (0,0,0,0))
    draw = ImageDraw = __import__("PIL.ImageDraw").ImageDraw

    d = draw.Draw(out, "RGBA")
    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = box
        d.rectangle([x1, y1, x2, y2], outline=(255,0,0), width=3)
        d.text((x1, max(y1-15,0)), f"{labels[i]} {scores[i]:.2f}", fill=(255,255,255))
    return out.convert("RGB")

@torch.inference_mode()
def run_semantic_segmentation(pil: Image.Image):
    model = get_semantic_seg_model()
    img_tensor = TF.to_tensor(pil).to(next(model.parameters()).device)
    out = model(img_tensor.unsqueeze(0))["out"][0]
    seg = out.argmax(0).detach().cpu().numpy().astype(np.uint8)
    return seg

def render_semantic_overlay(pil: Image.Image, segmap: np.ndarray, alpha: float = 0.5) -> Image.Image:
    palette = np.array([
        [0,0,0],[128,0,0],[0,128,0],[128,128,0],[0,0,128],
        [128,0,128],[0,128,128],[128,128,128],[64,0,0],[192,0,0],
    ], dtype=np.uint8)
    seg_rgb = palette[segmap % len(palette)]
    seg_img = Image.fromarray(seg_rgb, mode="RGB").resize(pil.size, Image.NEAREST)
    return Image.blend(pil.convert("RGB"), seg_img, alpha=float(alpha))

# -----------------------------------------------------------------------------
# Streamlit UI
# -----------------------------------------------------------------------------
st.set_page_config(page_title="Image Vision Suite", layout="wide")
st.title("🖼️ Image Vision Suite — Captioning + Segmentation")

uploaded = st.file_uploader("Upload an image", type=["jpg","jpeg","png"])
score_thresh = 0.5
alpha = 0.5

if uploaded:
    pil = Image.open(uploaded).convert("RGB")
    st.image(pil, caption="Original Image", use_column_width=True)

    col1, col2, col3, col4 = st.columns(4)

    if col1.button("Caption"):
        st.subheader("Generated Caption")
        st.write(run_caption(pil))

    if col2.button("Instance Seg"):
        boxes, labels, scores, masks = run_instance_segmentation(pil, score_thresh)
        st.subheader("Instance Segmentation")
        st.image(render_instance_overlay(pil, boxes, labels, scores, masks))

    if col3.button("Semantic Seg"):
        segmap = run_semantic_segmentation(pil)
        st.subheader("Semantic Segmentation")
        st.image(render_semantic_overlay(pil, segmap, alpha))

    if col4.button("All-in-One"):
        st.subheader("Generated Caption")
        st.write(run_caption(pil))

        boxes, labels, scores, masks = run_instance_segmentation(pil, score_thresh)
        st.subheader("Instance Segmentation")
        st.image(render_instance_overlay(pil, boxes, labels, scores, masks))

        segmap = run_semantic_segmentation(pil)
        st.subheader("Semantic Segmentation")
        st.image(render_semantic_overlay(pil, segmap, alpha))
