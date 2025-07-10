# 📦 Smart Package Damage Detection

Detect damaged packages automatically using deep learning (PyTorch) and FastAPI web app.

## ✅ Features
- Train a CNN to classify damaged / undamaged packages
- Simple web upload interface
- Modular design for future improvements

## 🚀 How to run

```bash
git clone ...
cd smart_package_damage_detection
pip install -r requirements.txt

# Preprocess images
python utils/preprocess.py

# Train model
python train.py

# Run web app
uvicorn app.main:app --reload

```

## 📂 Data Structure

The data structure should look like this:

```
data/processed/damaged/
data/processed/undamaged/
