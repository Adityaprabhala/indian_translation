# Indic MT Optimized Pipeline

An optimized multilingual machine translation pipeline with
custom Transformer architecture, KV-cache decoding, and ONNX export
for efficient inference.

This project focuses on building lightweight and fast translation
models for Indic and European languages.

---

## 🚀 Features

- Custom Transformer-based architecture
- Key-Value (KV) cache for fast decoding
- Beam search inference
- ONNX export support
- Optimized for low-latency inference
- Multilingual ready (Indic + English)

---

## 📁 Project Structure
 base.py # Model architecture

 inference.py # Beam search inference
 onnx_export.py # ONNX export script
 requirements.txt
 README.md


---

## ⚙️ Installation

Create a virtual environment (optional but recommended):

```bash
python -m venv venv
source venv/bin/activate


Install dependencies:

pip install -r requirements.txt

Usage
Run Inference
python inferencer.py

Export to ONNX
python onnx_export.py
