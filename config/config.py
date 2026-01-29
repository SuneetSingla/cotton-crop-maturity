"""
Configuration file for Cotton Crop Classifier
"""
import torch

class Config:
    # Dataset parameters
    DATASET_PATH = "data/raw"
    PROCESSED_PATH = "data/processed"
    IMG_SIZE = (224, 224)
    BATCH_SIZE = 32
    NUM_WORKERS = 4
    
    # Model parameters
    BACKBONE = "resnet50"  # Options: resnet50, efficientnet_b0, efficientnet_b3
    PRETRAINED = True
    NUM_STAGES = 4  # 4 growth phases
    DROPOUT = 0.3
    
    # Training parameters
    EPOCHS = 10
    LEARNING_RATE = 5e-4
    WEIGHT_DECAY = 1e-4
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Loss weights for multi-task learning
    STAGE_LOSS_WEIGHT = 2.0
    HEALTH_LOSS_WEIGHT = 0.5
    
    # Class names
    STAGE_CLASSES = [
        "Phase1_Vegetative",
        "Phase2_Flowering", 
        "Phase3_Bursting",
        "Phase4_HarvestReady"
    ]
    
    # Health assessment
    HEALTH_THRESHOLD = 70  # Below this is considered damaged
    
    # Augmentation parameters
    ROTATION_RANGE = 30
    BRIGHTNESS_RANGE = (0.7, 1.3)
    NOISE_STD = 0.05
    
    # Inference
    CONFIDENCE_THRESHOLD = 0.6
    MODEL_SAVE_PATH = "models/saved_models/best_model.pth"
    
    # API
    API_PORT = 5000
    API_HOST = "0.0.0.0"