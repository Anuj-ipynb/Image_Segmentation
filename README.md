# 🖼️ Image Vision Suite — Captioning + Segmentation (Streamlit)

An end-to-end demo that performs **image captioning**, **instance segmentation** (Mask R-CNN), and **semantic segmentation** (DeepLabV3) inside a single **Streamlit** app.

## ✨ Features

* Upload an image and choose between:

  * **Captioning** (ViT-GPT2 from Hugging Face).
  * **Instance Segmentation** (Mask R-CNN from TorchVision).
  * **Semantic Segmentation** (DeepLabV3 from TorchVision).
  * **All-in-One** (runs everything).
* GPU acceleration if available (`torch.cuda.is_available()`).
* Clean, interactive UI built with **Streamlit**.
* Lazy model loading with `st.cache_resource` for efficiency.

---

## 🚀 Quickstart

> Requires Python 3.9+ and a CUDA GPU is optional.

### 1. Clone the repo

```bash
git clone https://github.com/<your-username>/image-vision-suite.git
cd image-vision-suite
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/Mac
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the app

```bash
streamlit run app.py
```

Open the link in your browser (`http://localhost:8501` by default).

---

## 📦 Requirements

Main dependencies:

* `streamlit`
* `torch`
* `torchvision`
* `transformers`
* `Pillow`
* `numpy`

All listed in `requirements.txt`.

---

## 📂 Project Structure

```
image-vision-suite/
  app.py              # Main Streamlit app
  requirements.txt    # Dependencies
  README.md           # (this file)
  backend/            # Optional helpers (inference/models)
  examples/           # Sample test images
  tests/              # Placeholder tests
```

---

## 🖼️ Usage

1. Upload a `.jpg`/`.jpeg`/`.png` image.
2. Select:

   * **Caption** → Generates a text caption.
   * **Instance Seg** → Shows bounding boxes + masks.
   * **Semantic Seg** → Shows pixel-level segmentation.
   * **All-in-One** → Runs all three tasks.
3. Enjoy visual + textual outputs directly in the app.

---

## 📌 Notes

* Captioning model: [`nlpconnect/vit-gpt2-image-captioning`](https://huggingface.co/nlpconnect/vit-gpt2-image-captioning).
* Instance segmentation: `torchvision.models.detection.maskrcnn_resnet50_fpn`.
* Semantic segmentation: `torchvision.models.segmentation.deeplabv3_resnet50`.

---

## 📜 License

MIT
