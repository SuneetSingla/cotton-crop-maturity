"""
Robust Data Augmentation for Agricultural Images
Simulates real-world field conditions: dust, lighting variations, noise
"""
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import numpy as np

class AgriculturalAugmentation:
    def __init__(self, img_size=(224, 224), is_train=True):
        self.img_size = img_size
        self.is_train = is_train
        
    def get_train_transform(self):
        """Heavy augmentation for training - simulates field conditions"""
        return A.Compose([
            # Geometric transforms
            A.RandomRotate90(p=0.5),
            A.Rotate(limit=30, p=0.7, border_mode=cv2.BORDER_CONSTANT),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.3),
            A.ShiftScaleRotate(
                shift_limit=0.1, 
                scale_limit=0.2, 
                rotate_limit=15, 
                p=0.6
            ),
            
            # Perspective and distortion (camera angle variations)
            A.Perspective(scale=(0.05, 0.1), p=0.3),
            A.ElasticTransform(alpha=1, sigma=50, alpha_affine=50, p=0.2),
            
            # Lighting conditions (sun, shadows, time of day)
            A.RandomBrightnessContrast(
                brightness_limit=0.3, 
                contrast_limit=0.3, 
                p=0.8
            ),
            A.RandomGamma(gamma_limit=(70, 130), p=0.5),
            A.CLAHE(clip_limit=4.0, p=0.3),
            A.RandomShadow(
                shadow_roi=(0, 0.5, 1, 1),
                num_shadows_lower=1,
                num_shadows_upper=3,
                shadow_dimension=5,
                p=0.4
            ),
            
            # Color variations (different soil types, maturity stages)
            A.HueSaturationValue(
                hue_shift_limit=20,
                sat_shift_limit=30,
                val_shift_limit=20,
                p=0.6
            ),
            A.RGBShift(r_shift_limit=20, g_shift_limit=20, b_shift_limit=20, p=0.5),
            
            # Weather and environmental noise
            A.OneOf([
                A.GaussNoise(var_limit=(10.0, 50.0), p=1.0),  # Sensor noise
                A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.5), p=1.0),
                A.MultiplicativeNoise(multiplier=(0.9, 1.1), p=1.0),
            ], p=0.5),
            
            # Dust, dirt, moisture simulation
            A.RandomRain(
                slant_lower=-10,
                slant_upper=10,
                drop_length=20,
                drop_width=1,
                drop_color=(200, 200, 200),
                blur_value=3,
                brightness_coefficient=0.9,
                rain_type='drizzle',
                p=0.2
            ),
            A.RandomFog(fog_coef_lower=0.1, fog_coef_upper=0.3, p=0.15),
            
            # Blur (camera motion, focus issues)
            A.OneOf([
                A.MotionBlur(blur_limit=5, p=1.0),
                A.GaussianBlur(blur_limit=3, p=1.0),
                A.Defocus(radius=(1, 3), alias_blur=(0.1, 0.3), p=1.0),
            ], p=0.3),
            
            # Quality degradation (compression, pixelation)
            A.ImageCompression(quality_lower=60, quality_upper=100, p=0.3),
            A.Downscale(scale_min=0.75, scale_max=0.95, p=0.2),
            
            # Resize and normalize
            A.Resize(self.img_size[0], self.img_size[1]),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
            ToTensorV2()
        ])
    
    def get_val_transform(self):
        """Minimal augmentation for validation"""
        return A.Compose([
            A.Resize(self.img_size[0], self.img_size[1]),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
            ToTensorV2()
        ])
    
    def get_test_transform(self):
        """No augmentation for test/inference"""
        return self.get_val_transform()
    
    def __call__(self, image):
        if self.is_train:
            return self.get_train_transform()(image=image)['image']
        else:
            return self.get_val_transform()(image=image)['image']


def visualize_augmentation(image_path, save_path='augmentation_samples.jpg'):
    """Visualize augmentation effects"""
    import matplotlib.pyplot as plt
    
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    aug = AgriculturalAugmentation(is_train=True)
    transform = aug.get_train_transform()
    
    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    axes = axes.ravel()
    
    # Original
    axes[0].imshow(img)
    axes[0].set_title('Original')
    axes[0].axis('off')
    
    # Apply augmentation 11 times
    for i in range(1, 12):
        augmented = transform(image=img)['image']
        
        # Denormalize for visualization
        augmented = augmented.numpy().transpose(1, 2, 0)
        augmented = augmented * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
        augmented = np.clip(augmented, 0, 1)
        
        axes[i].imshow(augmented)
        axes[i].set_title(f'Augmented {i}')
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Augmentation samples saved to {save_path}")


if __name__ == "__main__":
    # Test augmentation
    aug_train = AgriculturalAugmentation(is_train=True)
    aug_val = AgriculturalAugmentation(is_train=False)
    
    print("Train transforms:", len(aug_train.get_train_transform()))
    print("Val transforms:", len(aug_val.get_val_transform()))