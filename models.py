import torch
import torchvision
from transformers import pipeline
from functools import lru_cache

def device() -> str:
    """Return 'cuda' if GPU is available, else 'cpu'."""
    return "cuda" if torch.cuda.is_available() else "cpu"

# -----------------------------------------------------------------------------
# Captioning Model
# -----------------------------------------------------------------------------
@lru_cache(maxsize=1)
def get_caption_pipeline():
    """
    Load and return the Hugging Face image captioning pipeline.
    Default model: nlpconnect/vit-gpt2-image-captioning
    """
    try:
        return pipeline(
            "image-to-text",
            model="nlpconnect/vit-gpt2-image-captioning",
            device=0 if device() == "cuda" else -1,
        )
    except Exception as e:
        raise RuntimeError(f"Failed to load captioning model: {e}")

# -----------------------------------------------------------------------------
# Instance Segmentation Model (Mask R-CNN)
# -----------------------------------------------------------------------------
@lru_cache(maxsize=1)
def get_instance_seg_model():
    """Load and return a pretrained Mask R-CNN (instance segmentation)."""
    try:
        model = torchvision.models.detection.maskrcnn_resnet50_fpn(
            weights=torchvision.models.detection.MaskRCNN_ResNet50_FPN_Weights.DEFAULT
        )
        return model.to(device()).eval()
    except Exception as e:
        raise RuntimeError(f"Failed to load instance segmentation model: {e}")

# -----------------------------------------------------------------------------
# Semantic Segmentation Model (DeepLabV3)
# -----------------------------------------------------------------------------
@lru_cache(maxsize=1)
def get_semantic_seg_model():
    """Load and return a pretrained DeepLabV3 (semantic segmentation)."""
    try:
        model = torchvision.models.segmentation.deeplabv3_resnet50(
            weights=torchvision.models.segmentation.DeepLabV3_ResNet50_Weights.DEFAULT
        )
        return model.to(device()).eval()
    except Exception as e:
        raise RuntimeError(f"Failed to load semantic segmentation model: {e}")

# -----------------------------------------------------------------------------
# COCO Categories
# -----------------------------------------------------------------------------
COCO_INSTANCE_CATEGORIES = [
    "__background__", "person","bicycle","car","motorcycle","airplane","bus","train","truck","boat",
    "traffic light","fire hydrant","__","stop sign","parking meter","bench","bird","cat","dog","horse",
    "sheep","cow","elephant","bear","zebra","giraffe","__","backpack","umbrella","__","__","handbag",
    "tie","suitcase","frisbee","skis","snowboard","sports ball","kite","baseball bat","baseball glove",
    "skateboard","surfboard","tennis racket","bottle","__","wine glass","cup","fork","knife","spoon",
    "bowl","banana","apple","sandwich","orange","broccoli","carrot","hot dog","pizza","donut","cake",
    "chair","couch","potted plant","bed","__","dining table","__","__","toilet","__","tv","laptop",
    "mouse","remote","keyboard","cell phone","microwave","oven","toaster","sink","refrigerator","__",
    "book","clock","vase","scissors","teddy bear","hair drier","toothbrush"
]
