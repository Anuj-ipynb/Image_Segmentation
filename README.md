# Image Vision Suite — Image Captioning + Segmentation (FastAPI + Vanilla Frontend)

A production-friendly demo that performs **image captioning**, **instance segmentation** (Mask R-CNN), and **semantic segmentation** (DeepLabV3) with a clean web UI.

## Features
- FastAPI backend with lazy, singleton model loading (GPU auto-use if available).
- Endpoints: `/api/caption`, `/api/segment/instance`, `/api/segment/semantic`, `/api/process`.
- Vanilla HTML/CSS/JS frontend (no build step).
- Optimizations: `torch.inference_mode()`, `.eval()`, batch=1, automatic GPU, minimal copies.
- CORS enabled for simple local static hosting.
- All-in-one `/api/process` returns caption + both overlays (base64).

## Quickstart

> Python 3.10+ recommended. A CUDA GPU is optional but speeds things up.

### 1) Create venv and install backend deps
```bash
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/Mac:
source .venv/bin/activate
pip install -r requirements.txt
```

> On first run the models will download from TorchVision/Hugging Face (~hundreds of MB).

### 2) Start the backend
```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```

### 3) Open the frontend
Run the Streamlit frontend:
```bash
cd frontend
streamlit run streamlit_app.py
```  
Then upload an image and try **Caption**, **Instance Seg**, **Semantic Seg**, or **All-in-One**.

- Health check: `http://localhost:8000/health`
- Interactive API docs (Swagger): `http://localhost:8000/docs`

## Notes
- Captioning model: `nlpconnect/vit-gpt2-image-captioning`. You can switch to BLIP:
  ```python
  pipeline("image-to-text", model="Salesforce/blip-image-captioning-base")
  ```
- Instance segmentation: `maskrcnn_resnet50_fpn` (TorchVision).  
- Semantic segmentation: `deeplabv3_resnet50` (TorchVision).

## Project Structure
```
image-vision-suite/
  backend/
    app.py
    inference.py
    models.py
    requirements.txt
  frontend/
    index.html
    app.js
    styles.css
  examples/
  tests/
  README.md
```

## Testing (basic smoke)
With backend running, you can open `http://localhost:8000/docs` and try endpoints using any test image.

---

**License:** MIT
