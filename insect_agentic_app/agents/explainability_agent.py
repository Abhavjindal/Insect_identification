import torch
import cv2
import numpy as np
from torchvision import transforms
from PIL import Image
import config


class ExplainabilityAgent:
    def __init__(self, model):
        self.model = model
        self.model.eval()
        self.device = config.DEVICE

        self.transform = transforms.Compose([
            transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
            transforms.ToTensor(),
        ])

    def generate_gradcam(self, image_path):
        image = Image.open(image_path).convert("RGB")
        input_tensor = self.transform(image).unsqueeze(0).to(self.device)

        features = None
        gradients = None

        def forward_hook(module, input, output):
            nonlocal features
            features = output

        def backward_hook(module, grad_in, grad_out):
            nonlocal gradients
            gradients = grad_out[0]

        # Hook last conv layer
        target_layer = self.model.backbone._blocks[-1]
        target_layer.register_forward_hook(forward_hook)
        target_layer.register_backward_hook(backward_hook)

        output, _ = self.model(input_tensor)
        pred_class = torch.argmax(output)

        self.model.zero_grad()
        output[0, pred_class].backward()

        pooled_gradients = torch.mean(gradients, dim=[0, 2, 3])
        for i in range(features.shape[1]):
            features[:, i, :, :] *= pooled_gradients[i]

        heatmap = torch.mean(features, dim=1).squeeze().cpu().detach().numpy()
        heatmap = np.maximum(heatmap, 0)
        heatmap /= np.max(heatmap)

        heatmap = cv2.resize(heatmap, (image.size[0], image.size[1]))
        heatmap = np.uint8(255 * heatmap)
        heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

        original = cv2.imread(image_path)
        superimposed = cv2.addWeighted(original, 0.6, heatmap, 0.4, 0)

        output_path = "gradcam_output.jpg"
        cv2.imwrite(output_path, superimposed)

        return output_path
