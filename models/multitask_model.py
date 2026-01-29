"""
Multi-Task CNN for Cotton Crop Classification
Simultaneous Stage Classification + Health Assessment
"""
import torch
import torch.nn as nn
import torchvision.models as models
from config.config import Config

class CottonMultiTaskModel(nn.Module):
    def __init__(self, num_stages=4, backbone='resnet50', pretrained=True):
        super(CottonMultiTaskModel, self).__init__()
        
        # Backbone Feature Extractor
        if backbone == 'resnet50':
            self.backbone = models.resnet50(pretrained=pretrained)
            feat_dim = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()  # Remove original FC layer
            
        elif backbone == 'efficientnet_b0':
            self.backbone = models.efficientnet_b0(pretrained=pretrained)
            feat_dim = self.backbone.classifier[1].in_features
            self.backbone.classifier = nn.Identity()
            
        elif backbone == 'efficientnet_b3':
            self.backbone = models.efficientnet_b3(pretrained=pretrained)
            feat_dim = self.backbone.classifier[1].in_features
            self.backbone.classifier = nn.Identity()
        
        # Shared Feature Refinement
        self.shared_fc = nn.Sequential(
            nn.Linear(feat_dim, 512),
            nn.ReLU(),
            nn.Dropout(Config.DROPOUT),
            nn.BatchNorm1d(512)
        )
        
        # Growth Stage Classification Head
        self.stage_head = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(Config.DROPOUT / 2),
            nn.Linear(256, num_stages)
        )
        
        # Health Assessment Head
        self.health_head = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(Config.DROPOUT / 2),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1),  # Single value: health score 0-100
            nn.Sigmoid()  # Output between 0-1, will multiply by 100
        )
        
    def forward(self, x):
        # Extract features from backbone
        features = self.backbone(x)
        
        # Shared feature refinement
        shared_features = self.shared_fc(features)
        
        # Task-specific predictions
        stage_logits = self.stage_head(shared_features)
        health_score = self.health_head(shared_features) * 100  # Scale to 0-100
        
        return stage_logits, health_score

    def get_feature_maps(self, x):
        """Extract intermediate feature maps for Grad-CAM"""
        # For ResNet, we want the output of layer4
        if hasattr(self.backbone, 'layer4'):
            x = self.backbone.conv1(x)
            x = self.backbone.bn1(x)
            x = self.backbone.relu(x)
            x = self.backbone.maxpool(x)
            
            x = self.backbone.layer1(x)
            x = self.backbone.layer2(x)
            x = self.backbone.layer3(x)
            feature_maps = self.backbone.layer4(x)
            return feature_maps
        return None


def create_model(config=Config):
    """Factory function to create model"""
    model = CottonMultiTaskModel(
        num_stages=config.NUM_STAGES,
        backbone=config.BACKBONE,
        pretrained=config.PRETRAINED
    )
    return model.to(config.DEVICE)


if __name__ == "__main__":
    # Test model
    model = create_model()
    dummy_input = torch.randn(4, 3, 224, 224).to(Config.DEVICE)
    stage_out, health_out = model(dummy_input)
    print(f"Stage output shape: {stage_out.shape}")  # [4, 4]
    print(f"Health output shape: {health_out.shape}")  # [4, 1]
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")