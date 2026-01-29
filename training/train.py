"""
Training script for Cotton Crop Multi-Task Model
Implements joint training for stage classification + health assessment
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import numpy as np
import os
from datetime import datetime

from config.config import Config
from models.multitask_model import create_model
from utils.data_loader import create_dataloaders
from utils.metrics import calculate_metrics, MetricTracker

class MultiTaskLoss(nn.Module):
    """Combined loss for multi-task learning"""
    def __init__(self, stage_weight=1.0, health_weight=0.8):
        super().__init__()
        self.stage_weight = stage_weight
        self.health_weight = health_weight
        self.ce_loss = nn.CrossEntropyLoss()
        self.mse_loss = nn.MSELoss()
        
    def forward(self, stage_logits, health_pred, stage_target, health_target):
        # Classification loss for growth stage
        stage_loss = self.ce_loss(stage_logits, stage_target)
        
        # Regression loss for health score
        health_loss = self.mse_loss(health_pred.squeeze(), health_target)
        
        # Combined weighted loss
        total_loss = (self.stage_weight * stage_loss + 
                     self.health_weight * health_loss)
        
        return total_loss, stage_loss, health_loss


class Trainer:
    def __init__(self, config=Config):
        self.config = config
        self.device = config.DEVICE
        
        # Create model
        self.model = create_model(config)
        
        # Loss and optimizer
        self.criterion = MultiTaskLoss(
            config.STAGE_LOSS_WEIGHT,
            config.HEALTH_LOSS_WEIGHT
        )
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=config.LEARNING_RATE,
            weight_decay=config.WEIGHT_DECAY
        )
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=5,
        )
        
        # Metrics
        self.metric_tracker = MetricTracker()
        
        # TensorBoard
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.writer = SummaryWriter(f'runs/cotton_classifier_{timestamp}')
        
        # Best model tracking
        self.best_val_loss = float('inf')
        self.best_val_acc = 0.0
        
    def train_epoch(self, train_loader, epoch):
        self.model.train()
        running_loss = 0.0
        running_stage_loss = 0.0
        running_health_loss = 0.0
        
        stage_correct = 0
        total_samples = 0
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{self.config.EPOCHS}')
        
        for images, stage_labels, health_scores, _ in pbar:
            images = images.to(self.device)
            stage_labels = stage_labels.to(self.device)
            health_scores = health_scores.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            stage_logits, health_pred = self.model(images)
            
            # Calculate loss
            loss, stage_loss, health_loss = self.criterion(
                stage_logits, health_pred, stage_labels, health_scores
            )
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Track metrics
            running_loss += loss.item()
            running_stage_loss += stage_loss.item()
            running_health_loss += health_loss.item()
            
            # Calculate accuracy
            _, predicted = torch.max(stage_logits, 1)
            stage_correct += (predicted == stage_labels).sum().item()
            total_samples += stage_labels.size(0)
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100 * stage_correct / total_samples:.2f}%'
            })
        
        # Epoch metrics
        epoch_loss = running_loss / len(train_loader)
        epoch_stage_loss = running_stage_loss / len(train_loader)
        epoch_health_loss = running_health_loss / len(train_loader)
        epoch_acc = 100 * stage_correct / total_samples
        
        return epoch_loss, epoch_stage_loss, epoch_health_loss, epoch_acc
    
    def validate(self, val_loader, epoch):
        self.model.eval()
        running_loss = 0.0
        running_stage_loss = 0.0
        running_health_loss = 0.0
        
        all_stage_preds = []
        all_stage_labels = []
        all_health_preds = []
        all_health_labels = []
        
        with torch.no_grad():
            for images, stage_labels, health_scores, _ in tqdm(val_loader, desc='Validating'):
                images = images.to(self.device)
                stage_labels = stage_labels.to(self.device)
                health_scores = health_scores.to(self.device)
                
                # Forward pass
                stage_logits, health_pred = self.model(images)
                
                # Calculate loss
                loss, stage_loss, health_loss = self.criterion(
                    stage_logits, health_pred, stage_labels, health_scores
                )
                
                running_loss += loss.item()
                running_stage_loss += stage_loss.item()
                running_health_loss += health_loss.item()
                
                # Collect predictions
                _, predicted = torch.max(stage_logits, 1)
                all_stage_preds.extend(predicted.cpu().numpy())
                all_stage_labels.extend(stage_labels.cpu().numpy())
                all_health_preds.extend(health_pred.squeeze().cpu().numpy())
                all_health_labels.extend(health_scores.cpu().numpy())
        
        # Calculate metrics
        val_loss = running_loss / len(val_loader)
        val_stage_loss = running_stage_loss / len(val_loader)
        val_health_loss = running_health_loss / len(val_loader)
        
        metrics = calculate_metrics(
            np.array(all_stage_labels),
            np.array(all_stage_preds),
            np.array(all_health_labels),
            np.array(all_health_preds)
        )
        
        return val_loss, val_stage_loss, val_health_loss, metrics
    
    def save_checkpoint(self, epoch, val_loss, val_acc, is_best=False):
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'val_loss': val_loss,
            'val_acc': val_acc,
            'config': self.config
        }
        
        # Save latest
        torch.save(checkpoint, 'models/saved_models/latest_model.pth')
        
        # Save best
        if is_best:
            torch.save(checkpoint, self.config.MODEL_SAVE_PATH)
            print(f"✓ Best model saved with val_acc: {val_acc:.2f}%")
    
    def train(self, train_loader, val_loader):
        print(f"\n{'='*60}")
        print(f"Starting Training")
        print(f"Device: {self.device}")
        print(f"Model: {self.config.BACKBONE}")
        print(f"Total epochs: {self.config.EPOCHS}")
        print(f"{'='*60}\n")
        
        for epoch in range(self.config.EPOCHS):
            # Train
            train_loss, train_stage_loss, train_health_loss, train_acc = self.train_epoch(train_loader, epoch)
            
            # Validate
            val_loss, val_stage_loss, val_health_loss, val_metrics = self.validate(val_loader, epoch)
            
            # Learning rate scheduling
            self.scheduler.step(val_loss)
            
            # Log to TensorBoard
            self.writer.add_scalars('Loss/total', {
                'train': train_loss,
                'val': val_loss
            }, epoch)
            self.writer.add_scalars('Loss/stage', {
                'train': train_stage_loss,
                'val': val_stage_loss
            }, epoch)
            self.writer.add_scalars('Loss/health', {
                'train': train_health_loss,
                'val': val_health_loss
            }, epoch)
            self.writer.add_scalar('Accuracy/train', train_acc, epoch)
            self.writer.add_scalar('Accuracy/val', val_metrics['accuracy'], epoch)
            self.writer.add_scalar('F1/val', val_metrics['f1_score'], epoch)
            self.writer.add_scalar('LR', self.optimizer.param_groups[0]['lr'], epoch)
            
            # Print results
            print(f"\nEpoch {epoch+1}/{self.config.EPOCHS}")
            print(f"Train - Loss: {train_loss:.4f}, Acc: {train_acc:.2f}%")
            print(f"Val   - Loss: {val_loss:.4f}, Acc: {val_metrics['accuracy']:.2f}%, F1: {val_metrics['f1_score']:.4f}")
            print(f"Val Health MAE: {val_metrics['health_mae']:.2f}")
            
            # Save checkpoints
            is_best = val_metrics['accuracy'] > self.best_val_acc
            if is_best:
                self.best_val_acc = val_metrics['accuracy']
                self.best_val_loss = val_loss
            
            self.save_checkpoint(epoch, val_loss, val_metrics['accuracy'], is_best)
        
        self.writer.close()
        print(f"\n{'='*60}")
        print(f"Training Complete!")
        print(f"Best Val Accuracy: {self.best_val_acc:.2f}%")
        print(f"Best Val Loss: {self.best_val_loss:.4f}")
        print(f"{'='*60}\n")


if __name__ == "__main__":
    # Create necessary directories
    os.makedirs('models/saved_models', exist_ok=True)
    os.makedirs('runs', exist_ok=True)
    
    # Load data
    train_loader, val_loader = create_dataloaders(
        Config.DATASET_PATH,
        batch_size=Config.BATCH_SIZE
    )
    
    # Train
    trainer = Trainer(Config)
    trainer.train(train_loader, val_loader)