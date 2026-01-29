"""
Grad-CAM Visualization for Cotton Classifier
Shows which regions influence stage and health predictions
"""
import torch
import torch.nn.functional as F
import numpy as np
import cv2
import matplotlib.pyplot as plt
from PIL import Image
import os

class GradCAM:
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
    
    def generate_cam(self, input_image, target_class=None, task='stage'):
        """
        Generate Grad-CAM heatmap
        
        Args:
            input_image: preprocessed image tensor [1, 3, H, W]
            target_class: class index to visualize (None = predicted class)
            task: 'stage' or 'health'
        """
        self.model.eval()
        
        # Forward pass
        stage_logits, health_pred = self.model(input_image)
        
        # Select target based on task
        if task == 'stage':
            if target_class is None:
                target_class = stage_logits.argmax(dim=1).item()
            score = stage_logits[0, target_class]
        else:  # health
            score = health_pred[0]
        
        # Backward pass
        self.model.zero_grad()
        score.backward(retain_graph=True)
        
        # Calculate Grad-CAM
        gradients = self.gradients[0]  # [C, H, W]
        activations = self.activations[0]  # [C, H, W]
        
        # Global average pooling of gradients
        weights = gradients.mean(dim=(1, 2))  # [C]
        
        # Weighted combination of activation maps
        cam = torch.zeros(
        activations.shape[1:],
        dtype=torch.float32,
        device=activations.device
        )

        for i, w in enumerate(weights):
            cam += w * activations[i]
        
        # ReLU and normalize
        cam = F.relu(cam)
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        
        return cam.cpu().numpy(), target_class, score.item()
    
    def overlay_heatmap(self, heatmap, original_image, alpha=0.5, colormap=cv2.COLORMAP_JET):
        """
        Overlay heatmap on original image
        
        Args:
            heatmap: numpy array [H, W]
            original_image: numpy array [H, W, 3]
            alpha: transparency
        """
        # Resize heatmap to match image
        heatmap_resized = cv2.resize(heatmap, (original_image.shape[1], original_image.shape[0]))
        
        # Apply colormap
        heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_resized), colormap)
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
        
        # Overlay
        overlayed = cv2.addWeighted(original_image, 1 - alpha, heatmap_colored, alpha, 0)
        
        return overlayed, heatmap_colored


def visualize_dual_gradcam(model, image_path, device, save_path='gradcam_analysis.jpg'):
    """
    Generate dual Grad-CAM: one for stage, one for health
    """
    from config.config import Config
    from utils.augmentation import AgriculturalAugmentation
    
    # Load and preprocess image
    original_img = cv2.imread(image_path)
    original_img = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)
    
    img_pil = Image.open(image_path).convert('RGB')
    img_array = np.array(img_pil)
    
    transform = AgriculturalAugmentation(is_train=False).get_val_transform()
    img_tensor = transform(image=img_array)['image'].unsqueeze(0).to(device)
    
    # Get target layer (ResNet layer4)
    if hasattr(model.backbone, 'layer4'):
        target_layer = model.backbone.layer4[-1]
    else:
        raise ValueError("Model doesn't have recognizable layer4")
    
    # Generate Grad-CAMs
    gradcam = GradCAM(model, target_layer)
    
    # Stage Grad-CAM
    cam_stage, pred_class, stage_score = gradcam.generate_cam(img_tensor, task='stage')
    overlay_stage, heatmap_stage = gradcam.overlay_heatmap(cam_stage, original_img)
    
    # Health Grad-CAM
    cam_health, _, health_score = gradcam.generate_cam(img_tensor, task='health')
    overlay_health, heatmap_health = gradcam.overlay_heatmap(cam_health, original_img)
    
    # Get predictions
    with torch.no_grad():
        stage_logits, health_pred = model(img_tensor)
        stage_probs = F.softmax(stage_logits, dim=1)[0]
    
    # Create visualization
    fig = plt.figure(figsize=(18, 10))
    
    # Original
    ax1 = plt.subplot(2, 3, 1)
    ax1.imshow(original_img)
    ax1.set_title('Original Image', fontsize=14, fontweight='bold')
    ax1.axis('off')
    
    # Stage heatmap
    ax2 = plt.subplot(2, 3, 2)
    ax2.imshow(heatmap_stage)
    ax2.set_title('Stage Attention Heatmap', fontsize=14, fontweight='bold')
    ax2.axis('off')
    
    # Stage overlay
    ax3 = plt.subplot(2, 3, 3)
    ax3.imshow(overlay_stage)
    stage_name = Config.STAGE_CLASSES[pred_class]
    ax3.set_title(f'Stage: {stage_name}\nConfidence: {stage_probs[pred_class]:.2%}', 
                  fontsize=14, fontweight='bold')
    ax3.axis('off')
    
    # Health heatmap
    ax4 = plt.subplot(2, 3, 5)
    ax4.imshow(heatmap_health)
    ax4.set_title('Health Attention Heatmap', fontsize=14, fontweight='bold')
    ax4.axis('off')
    
    # Health overlay
    ax5 = plt.subplot(2, 3, 6)
    ax5.imshow(overlay_health)
    health_status = 'Healthy' if health_pred.item() >= Config.HEALTH_THRESHOLD else 'Damaged'
    ax5.set_title(f'Health: {health_status}\nScore: {health_pred.item():.1f}/100', 
                  fontsize=14, fontweight='bold')
    ax5.axis('off')
    
    # Prediction details
    ax6 = plt.subplot(2, 3, 4)
    ax6.axis('off')
    
    # Stage probabilities
    details_text = "Stage Probabilities:\n"
    for i, (cls, prob) in enumerate(zip(Config.STAGE_CLASSES, stage_probs)):
        marker = '→' if i == pred_class else ' '
        details_text += f"{marker} {cls}: {prob:.2%}\n"
    
    details_text += f"\nHealth Analysis:\n"
    details_text += f"Score: {health_pred.item():.1f}/100\n"
    details_text += f"Status: {health_status}\n"
    
    ax6.text(0.1, 0.5, details_text, fontsize=12, family='monospace',
             verticalalignment='center', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Grad-CAM visualization saved to {save_path}")
    
    return pred_class, health_pred.item()


if __name__ == "__main__":
    from config.config import Config
    from models.multitask_model import create_model
    
    # Load model
    model = create_model(Config)
    checkpoint = torch.load(
    Config.MODEL_SAVE_PATH,
    map_location=Config.DEVICE,
    weights_only=False)

    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # Test with sample image
    test_image = "test_samples/h296.jpg"
    if os.path.exists(test_image):
        visualize_dual_gradcam(model, test_image, Config.DEVICE)
    else:
        print(f"Test image not found: {test_image}")