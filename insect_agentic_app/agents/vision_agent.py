import torch
import torchvision.transforms as transforms
from PIL import Image
import config
import pickle

from model.efficientnet_attention import EfficientNetCBAM


class VisionAgent:
    def __init__(self):
        self.device = config.DEVICE

        # Load class names from embeddings file
        with open(config.EMBEDDINGS_PATH, "rb") as f:
            _, _, self.classes = pickle.load(f)

        # Load model
        self.model = EfficientNetCBAM(num_classes=len(self.classes))
        self.model.load_state_dict(torch.load(config.MODEL_SAVE_PATH, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()

        # Image preprocessing
        self.transform = transforms.Compose([
            transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
            transforms.ToTensor(),
        ])

    def predict(self, image_path):
        image = Image.open(image_path).convert("RGB")
        image = self.transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            outputs, embedding = self.model(image)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)

        result = {
            "class": self.classes[predicted.item()],
            "confidence": confidence.item(),
            "embedding": embedding.squeeze().cpu()
        }

        return result
