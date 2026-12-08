"""Predict the emotion in a face image using the trained ResNet18 checkpoint.

Usage:
    python demo.py path/to/face.jpg [--weights resnet18_emotion.pth]
"""
import argparse

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

CLASSES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]

# Same preprocessing as the evaluation transform in the notebook
TF = transforms.Compose([
    transforms.Grayscale(3),
    transforms.Resize(96),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def load_model(weights_path: str, device: str) -> nn.Module:
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.to(device).eval()
    return model


def predict(model: nn.Module, image_path: str, device: str):
    img = Image.open(image_path).convert("L")  # any input becomes grayscale
    x = TF(img).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1).squeeze(0).cpu()
    return probs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--weights", default="resnet18_emotion.pth")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(args.weights, device)
    probs = predict(model, args.image, device)

    best = int(probs.argmax())
    print(f"Predicted emotion: {CLASSES[best]} ({probs[best]:.1%})")
    print("-" * 30)
    for name, p in sorted(zip(CLASSES, probs.tolist()), key=lambda t: -t[1]):
        print(f"{name:>9}: {p:.1%}")


if __name__ == "__main__":
    main()
