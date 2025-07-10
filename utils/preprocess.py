# utils/preprocess.py
import os
from PIL import Image
from torchvision import transforms

input_dir = 'data/raw'
output_dir = 'data/processed'
os.makedirs(output_dir, exist_ok=True)

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10)
])

def preprocess_images():
    for filename in os.listdir(input_dir):
        if filename.endswith('.jpg') or filename.endswith('.png'):
            img = Image.open(os.path.join(input_dir, filename))
            img_t = transform(img)
            img_t.save(os.path.join(output_dir, filename))
            print(f"Processed: {filename}")

if __name__ == "__main__":
    preprocess_images()
