import os
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import matplotlib.pyplot as plt
from dinov2.models.vision_transformer import vit_base

# === CONFIG ===
DATA_DIR = "assam_animals"
BATCH_SIZE = 32
EPOCHS = 15
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# === LOAD DINOv2 BACKBONE ===
dinov2 = vit_base()
dinov2.eval()
dinov2.to(DEVICE)

# Freeze DINOv2 backbone
for param in dinov2.parameters():
    param.requires_grad = False

# === TRANSFORMS ===
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5]*3, std=[0.5]*3)
])

# === DATASET ===
dataset = datasets.ImageFolder(DATA_DIR, transform=transform)
class_names = dataset.classes
print(f"✅ Classes: {class_names}")
train_loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

# === DYNAMICALLY CHECK FEATURE SIZE ===
with torch.no_grad():
    dummy_input = torch.randn(1, 3, 224, 224).to(DEVICE)
    dummy_features = dinov2(dummy_input)
    feature_dim = dummy_features.shape[1]

# === CLASSIFIER HEAD ===
classifier = nn.Sequential(
    nn.Linear(feature_dim, 256),
    nn.ReLU(),
    nn.Linear(256, len(class_names))
).to(DEVICE)

# === LOSS & OPTIMIZER ===
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(classifier.parameters(), lr=1e-4)

# === TRACKING ===
epoch_losses = []
epoch_accuracies = []

# === TRAINING LOOP ===
for epoch in range(EPOCHS):
    total_loss = 0
    correct = 0
    total = 0

    for imgs, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)

        with torch.no_grad():
            features = dinov2(imgs)

        outputs = classifier(features)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    acc = 100 * correct / total
    epoch_losses.append(total_loss)
    epoch_accuracies.append(acc)

    print(f"✅ Epoch {epoch+1}: Loss={total_loss:.4f}, Accuracy={acc:.2f}%")

    torch.save(classifier.state_dict(), "classifier.pth")

# === PLOT ===
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(range(1, EPOCHS+1), epoch_losses, marker='o')
plt.title('Training Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')

plt.subplot(1, 2, 2)
plt.plot(range(1, EPOCHS+1), epoch_accuracies, marker='o', color='green')
plt.title('Training Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy (%)')

plt.tight_layout()
plt.savefig("training_metrics.png")
plt.show()

print("🎉 Training complete! Classifier saved as 'classifier.pth'")