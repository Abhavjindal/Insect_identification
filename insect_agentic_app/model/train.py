import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from tqdm import tqdm
import pickle

from insect_agentic_app.model.efficientnet_attention import EfficientNetCBAM
from insect_agentic_app import config


# ===== DEVICE =====
device = config.DEVICE

# ===== DATA TRANSFORMS =====
train_transforms = transforms.Compose([
    transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
])

# ===== DATASET =====
dataset = datasets.ImageFolder(config.DATASET_PATH, transform=train_transforms)

train_loader = DataLoader(
    dataset,
    batch_size=config.BATCH_SIZE,
    shuffle=True
)

# ===== MODEL =====
num_classes = len(dataset.classes)
model = EfficientNetCBAM(num_classes=num_classes)
model.to(device)

# ===== LOSS & OPTIMIZER =====
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)

# ===== TRAINING LOOP =====
for epoch in range(config.NUM_EPOCHS):
    model.train()
    running_loss = 0.0

    for images, labels in tqdm(train_loader):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs, _ = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    print(f"Epoch [{epoch+1}/{config.NUM_EPOCHS}], Loss: {running_loss/len(train_loader):.4f}")

# ===== SAVE MODEL =====
torch.save(model.state_dict(), config.MODEL_SAVE_PATH)

# ===== SAVE EMBEDDINGS =====
model.eval()
embeddings = []
labels_list = []

with torch.no_grad():
    for images, labels in train_loader:
        images = images.to(device)
        _, features = model(images)

        embeddings.append(features.cpu())
        labels_list.append(labels)

embeddings = torch.cat(embeddings)
labels_list = torch.cat(labels_list)

with open(config.EMBEDDINGS_PATH, "wb") as f:
    pickle.dump((embeddings, labels_list, dataset.classes), f)

print("Training Complete. Model & embeddings saved.")
