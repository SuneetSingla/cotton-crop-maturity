"""
Custom Dataset for Cotton Crop Images
Handles multi-task labels: growth stage + health score
"""
import os
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import numpy as np
import json
from sklearn.model_selection import train_test_split
from config.config import Config
from utils.augmentation import AgriculturalAugmentation

class CottonDataset(Dataset):
    def __init__(self, image_paths, stage_labels, health_scores, transform=None):
        """
        Args:
            image_paths: List of image file paths
            stage_labels: List of growth stage labels (0-3)
            health_scores: List of health scores (0-100)
            transform: Augmentation transform
        """
        self.image_paths = image_paths
        self.stage_labels = stage_labels
        self.health_scores = health_scores
        self.transform = transform
        
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        # Load image
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')
        image = np.array(image)
        
        # Apply transforms
        if self.transform:
            image = self.transform(image=image)['image']
        
        # Get labels
        stage_label = torch.tensor(self.stage_labels[idx], dtype=torch.long)
        health_score = torch.tensor(self.health_scores[idx], dtype=torch.float32)
        
        return image, stage_label, health_score, img_path


def load_dataset_from_folders(data_root, annotations_file=None):

    image_paths = []
    stage_labels = []
    health_scores = []

    stage_folders = [
        "phase1_vegetative",
        "phase2_flowering",
        "phase3_bursting",
        "phase4_harvest_ready"
    ]

    for stage_idx, folder in enumerate(stage_folders):
        folder_path = os.path.join(data_root, folder)

        for img_file in os.listdir(folder_path):
            if img_file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                img_path = os.path.join(folder_path, img_file)

                image_paths.append(img_path)
                stage_labels.append(stage_idx)

                # health score logic
                if stage_idx == 0:
                    health_score = np.random.uniform(90, 100)
                elif stage_idx == 1:
                    health_score = np.random.uniform(65, 80)
                elif stage_idx == 2:
                    health_score = np.random.uniform(40, 60)
                else:
                    health_score = np.random.uniform(15, 35)

                health_scores.append(health_score)

    return image_paths, stage_labels, health_scores


def create_dataloaders(data_root, annotations_file=None, train_split=0.8, batch_size=32):
    """Create train and validation dataloaders"""
    
    # Load all data
    image_paths, stage_labels, health_scores = load_dataset_from_folders(data_root, annotations_file)
    
    print(f"Total samples loaded: {len(image_paths)}")
    print(f"Stage distribution: {np.bincount(stage_labels)}")
    print(f"Health score range: {min(health_scores):.1f} - {max(health_scores):.1f}")
    
    # Split data
    train_paths, val_paths, train_stages, val_stages, train_health, val_health = train_test_split(
        image_paths, stage_labels, health_scores,
        train_size=train_split,
        random_state=42,
        stratify=stage_labels  # Ensure balanced split
    )
    
    # Create datasets
    train_transform = AgriculturalAugmentation(img_size=Config.IMG_SIZE, is_train=True).get_train_transform()
    val_transform = AgriculturalAugmentation(img_size=Config.IMG_SIZE, is_train=False).get_val_transform()
    
    train_dataset = CottonDataset(train_paths, train_stages, train_health, transform=train_transform)
    val_dataset = CottonDataset(val_paths, val_stages, val_health, transform=val_transform)
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=Config.NUM_WORKERS,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=Config.NUM_WORKERS,
        pin_memory=True
    )
    
    return train_loader, val_loader


def create_sample_annotations(data_root, output_file='annotations.json'):
    """
    Create sample annotations file for health scores
    Run this once to generate a template
    """
    annotations = {}
    
    for root, dirs, files in os.walk(data_root):
        for file in files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                # Generate random health scores (you should manually annotate these)
                annotations[file] = {
                    'health_score': np.random.uniform(50, 100),
                    'has_damage': np.random.choice([True, False], p=[0.2, 0.8]),
                    'damage_type': 'bollworm' if np.random.rand() > 0.5 else 'discoloration'
                }
    
    with open(output_file, 'w') as f:
        json.dump(annotations, f, indent=2)
    
    print(f"Sample annotations created: {output_file}")
    print(f"Total images: {len(annotations)}")


if __name__ == "__main__":
    # Test dataloader
    from config.config import Config
    
    if os.path.exists(Config.DATASET_PATH):
        train_loader, val_loader = create_dataloaders(Config.DATASET_PATH)
        
        print(f"\nTrain batches: {len(train_loader)}")
        print(f"Val batches: {len(val_loader)}")
        
        # Test batch
        for images, stages, health, paths in train_loader:
            print(f"\nBatch shapes:")
            print(f"Images: {images.shape}")
            print(f"Stages: {stages.shape}")
            print(f"Health: {health.shape}")
            break
    else:
        print(f"Dataset path not found: {Config.DATASET_PATH}")
        print("Creating sample annotations template...")
        # create_sample_annotations(Config.DATASET_PATH)