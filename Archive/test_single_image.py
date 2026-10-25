import torch
from torchvision import transforms
from PIL import Image
from dinov2.models.vision_transformer import vit_base
import torch.nn as nn

# === CONFIG ===
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CLASS_NAMES = ["elephant", "rhino"]
IMG_PATH = "/Users/krishank/Downloads/Gemini_Generated_Image_78hi5y78hi5y78hi.png"

# === DINOv2 BACKBONE ===
dinov2 = vit_base()
dinov2.eval().to(DEVICE)
for p in dinov2.parameters():
    p.requires_grad = False

# === TRANSFORM ===
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5]*3, std=[0.5]*3)
])

# === LOAD IMAGE ===
image = Image.open(IMG_PATH).convert("RGB")
image_tensor = transform(image).unsqueeze(0).to(DEVICE)

# === EXTRACT FEATURES ===
with torch.no_grad():
    features = dinov2(image_tensor)

# === CLASSIFIER ===
classifier = nn.Sequential(
    nn.Linear(features.shape[1], 256),
    nn.ReLU(),
    nn.Linear(256, len(CLASS_NAMES))
).to(DEVICE)

print(classifier)

classifier.load_state_dict(torch.load("classifier.pth", map_location=DEVICE))
classifier.eval()

# === PREDICT ===
with torch.no_grad():
    output = classifier(features)
    pred_idx = output.argmax(dim=1).item()
    pred_label = CLASS_NAMES[pred_idx]
    print(f"🔍 Predicted class: {pred_label}")