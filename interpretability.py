import os
import sys
import argparse
import cv2
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

# Add root folder to path for execution as script or module
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.augmentations import AnatomicallyConstrainedAugmentations
from src.model import DownstreamClassifier

class GradCAM:
    """Grad-CAM visualizer for PyTorch CNN backbones."""
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_full_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output.detach()

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate_heatmap(self, img_tensor, class_idx=None):
        self.model.zero_grad()
        
        # Forward pass
        output = self.model(img_tensor)
        
        if class_idx is None:
            class_idx = torch.argmax(output, dim=1).item()
            
        # Backward pass
        loss = output[0, class_idx]
        loss.backward()
        
        # Average gradients across spatial dimensions
        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
        
        # Weighted combination of activations
        cam = torch.sum(weights * self.activations, dim=1).squeeze(0)
        
        cam = torch.clamp(cam, min=0)
        
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam.cpu().numpy(), class_idx

def overlay_heatmap(img_path, heatmap):
    img = cv2.imread(img_path)
    h, w = img.shape[:2]
    
    heatmap_resized = cv2.resize(heatmap, (w, h))
    heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
    
    overlay = cv2.addWeighted(img, 0.6, heatmap_color, 0.4, 0)
    return overlay

def parse_args():
    parser = argparse.ArgumentParser(description="AC-SSL Grad-CAM Visualization")
    parser.add_argument("--img_path", type=str, required=True, help="Path to input chest radiograph image")
    parser.add_argument("--model_path", type=str, required=True, help="Path to trained model checkpoint")
    parser.add_argument("--save_path", type=str, default="results/gradcam_result.png", help="Path to save the resulting overlay")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Device to use")
    return parser.parse_args()

def main():
    args = parse_args()
    
    # Ensure save directory exists
    save_dir = os.path.dirname(args.save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    
    print(f"Loading model checkpoint from {args.model_path}...")
    checkpoint = torch.load(args.model_path, map_location="cpu")
    model = DownstreamClassifier(num_classes=2)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(args.device)
    model.eval()
    
    target_layer = model.backbone[7][-1]
    
    gradcam = GradCAM(model, target_layer)
    
    img_gray = cv2.imread(args.img_path, cv2.IMREAD_GRAYSCALE)
    if img_gray is None:
        raise FileNotFoundError(f"Image not found at {args.img_path}")
        
    val_transform = AnatomicallyConstrainedAugmentations(is_training=False, return_pairs=False)
    processed_img = val_transform(img_gray)
    
    img_rgb = cv2.cvtColor(processed_img, cv2.COLOR_GRAY2RGB)
    img_t = torch.tensor(img_rgb, dtype=torch.float32).permute(2, 0, 1) / 255.0
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    img_normalized = ((img_t - mean) / std).unsqueeze(0).to(args.device)
    
    heatmap, pred_class = gradcam.generate_heatmap(img_normalized)
    
    temp_processed_path = "temp_processed.png"
    cv2.imwrite(temp_processed_path, img_rgb)
    
    overlay = overlay_heatmap(temp_processed_path, heatmap)
    
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.imshow(img_rgb)
    plt.title("Processed Input")
    plt.axis("off")
    
    plt.subplot(1, 2, 2)
    plt.imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
    plt.title(f"Grad-CAM (Predicted Class: {pred_class})")
    plt.axis("off")
    
    plt.tight_layout()
    plt.savefig(args.save_path, bbox_inches='tight', dpi=300)
    plt.close()
    
    if os.path.exists(temp_processed_path):
        os.remove(temp_processed_path)
        
    print(f"Grad-CAM heatmap saved successfully to {args.save_path}")

if __name__ == "__main__":
    main()
