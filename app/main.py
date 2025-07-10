# app/main.py
import utils.http_session
import utils.transport
import utils.session
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import HTMLResponse
import torch
from torchvision import models, transforms
from PIL import Image
from fastapi.staticfiles import StaticFiles
import os

app = FastAPI()

# Serve the frontend directory as static files
app.mount("/frontend", StaticFiles(directory=os.path.join(os.path.dirname(__file__), "frontend")), name="frontend")

model = models.resnet18(pretrained=False)
model.fc = torch.nn.Linear(model.fc.in_features, 2)
model.load_state_dict(torch.load('models/damage_detector.pth', map_location='cpu'))
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

@app.get("/", response_class=HTMLResponse)
def read_root():
    with open(os.path.join(os.path.dirname(__file__), "frontend", "index.html"), encoding="utf-8") as f:
        return f.read()

@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    img = Image.open(file.file)
    img_t = transform(img).unsqueeze(0)
    with torch.no_grad():
        output = model(img_t)
        _, pred = torch.max(output, 1)
    label = "damaged" if pred.item() == 1 else "undamaged"
    return {"prediction": label}
