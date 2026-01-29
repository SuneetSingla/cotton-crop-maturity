"""
Metrics and evaluation utilities for Cotton Classifier
"""
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, classification_report, mean_absolute_error
)
import matplotlib.pyplot as plt
import seaborn as sns

class MetricTracker:
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.stage_preds = []
        self.stage_labels = []
        self.health_preds = []
        self.health_labels = []
    
    def update(self, stage_pred, stage_label, health_pred, health_label):
        self.stage_preds.extend(stage_pred)
        self.stage_labels.extend(stage_label)
        self.health_preds.extend(health_pred)
        self.health_labels.extend(health_label)
    
    def compute(self):
        return calculate_metrics(
            np.array(self.stage_labels),
            np.array(self.stage_preds),
            np.array(self.health_labels),
            np.array(self.health_preds)
        )

def calculate_metrics(stage_labels, stage_preds, health_labels, health_preds):
    """
    Calculate comprehensive metrics for both tasks
    
    Args:
        stage_labels: Ground truth stage labels
        stage_preds: Predicted stage labels
        health_labels: Ground truth health scores
        health_preds: Predicted health scores
    
    Returns:
        Dictionary of metrics
    """
    # Stage classification metrics
    accuracy = accuracy_score(stage_labels, stage_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        stage_labels, stage_preds, average='weighted', zero_division=0
    )
    
    # Per-class metrics
    per_class_precision, per_class_recall, per_class_f1, support = \
        precision_recall_fscore_support(stage_labels, stage_preds, average=None, zero_division=0)
    
    # Health assessment metrics
    health_mae = mean_absolute_error(health_labels, health_preds)
    health_rmse = np.sqrt(np.mean((health_labels - health_preds) ** 2))
    
    # Health classification accuracy (healthy vs damaged)
    from config.config import Config
    health_threshold = Config.HEALTH_THRESHOLD
    health_binary_labels = (health_labels >= health_threshold).astype(int)
    health_binary_preds = (health_preds >= health_threshold).astype(int)
    health_accuracy = accuracy_score(health_binary_labels, health_binary_preds)
    
    metrics = {
        'accuracy': accuracy * 100,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'per_class_precision': per_class_precision.tolist(),
        'per_class_recall': per_class_recall.tolist(),
        'per_class_f1': per_class_f1.tolist(),
        'support': support.tolist(),
        'health_mae': health_mae,
        'health_rmse': health_rmse,
        'health_accuracy': health_accuracy * 100
    }
    
    return metrics

def plot_confusion_matrix(stage_labels, stage_preds, class_names, save_path='confusion_matrix.png'):
    """Plot confusion matrix for stage classification"""
    cm = confusion_matrix(stage_labels, stage_preds)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names,
                yticklabels=class_names,
                cbar_kws={'label': 'Count'})
    plt.title('Stage Classification Confusion Matrix', fontsize=16, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Confusion matrix saved to {save_path}")

def plot_health_scatter(health_labels, health_preds, save_path='health_scatter.png'):
    """Plot predicted vs actual health scores"""
    plt.figure(figsize=(10, 8))
    
    plt.scatter(health_labels, health_preds, alpha=0.5, s=50)
    
    # Perfect prediction line
    min_val = min(health_labels.min(), health_preds.min())
    max_val = max(health_labels.max(), health_preds.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
    
    # Calculate metrics
    mae = mean_absolute_error(health_labels, health_preds)
    rmse = np.sqrt(np.mean((health_labels - health_preds) ** 2))
    
    plt.xlabel('Actual Health Score', fontsize=12)
    plt.ylabel('Predicted Health Score', fontsize=12)
    plt.title(f'Health Score Prediction\nMAE: {mae:.2f}, RMSE: {rmse:.2f}', 
              fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Health scatter plot saved to {save_path}")

def generate_classification_report(stage_labels, stage_preds, class_names, save_path='classification_report.txt'):
    """Generate and save classification report"""
    report = classification_report(stage_labels, stage_preds, target_names=class_names)
    
    with open(save_path, 'w') as f:
        f.write("="*60 + "\n")
        f.write("Cotton Crop Stage Classification Report\n")
        f.write("="*60 + "\n\n")
        f.write(report)
        f.write("\n" + "="*60 + "\n")
    
    print(f"Classification report saved to {save_path}")
    return report

def plot_training_curves(train_losses, val_losses, train_accs, val_accs, save_path='training_curves.png'):
    """Plot training and validation curves"""
    epochs = range(1, len(train_losses) + 1)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Loss curves
    ax1.plot(epochs, train_losses, 'b-', label='Train Loss', linewidth=2)
    ax1.plot(epochs, val_losses, 'r-', label='Val Loss', linewidth=2)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Accuracy curves
    ax2.plot(epochs, train_accs, 'b-', label='Train Accuracy', linewidth=2)
    ax2.plot(epochs, val_accs, 'r-', label='Val Accuracy', linewidth=2)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy (%)', fontsize=12)
    ax2.set_title('Training and Validation Accuracy', fontsize=14, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Training curves saved to {save_path}")

def evaluate_model_comprehensive(model, test_loader, device, save_dir='evaluation_results'):
    """
    Comprehensive model evaluation with all visualizations
    """
    import os
    import torch
    import torch.nn.functional as F
    from config.config import Config
    
    os.makedirs(save_dir, exist_ok=True)
    
    model.eval()
    all_stage_preds = []
    all_stage_labels = []
    all_health_preds = []
    all_health_labels = []
    
    print("Running evaluation...")
    with torch.no_grad():
        for images, stage_labels, health_scores, _ in test_loader:
            images = images.to(device)
            
            stage_logits, health_pred = model(images)
            _, predicted = torch.max(stage_logits, 1)
            
            all_stage_preds.extend(predicted.cpu().numpy())
            all_stage_labels.extend(stage_labels.numpy())
            all_health_preds.extend(health_pred.squeeze().cpu().numpy())
            all_health_labels.extend(health_scores.numpy())
    
    # Convert to arrays
    all_stage_labels = np.array(all_stage_labels)
    all_stage_preds = np.array(all_stage_preds)
    all_health_labels = np.array(all_health_labels)
    all_health_preds = np.array(all_health_preds)
    
    # Calculate metrics
    metrics = calculate_metrics(all_stage_labels, all_stage_preds, 
                                all_health_labels, all_health_preds)
    
    # Generate visualizations
    plot_confusion_matrix(all_stage_labels, all_stage_preds, 
                         Config.STAGE_CLASSES,
                         save_path=os.path.join(save_dir, 'confusion_matrix.png'))
    
    plot_health_scatter(all_health_labels, all_health_preds,
                       save_path=os.path.join(save_dir, 'health_scatter.png'))
    
    report = generate_classification_report(all_stage_labels, all_stage_preds,
                                           Config.STAGE_CLASSES,
                                           save_path=os.path.join(save_dir, 'classification_report.txt'))
    
    # Print summary
    print("\n" + "="*60)
    print("Evaluation Summary")
    print("="*60)
    print(f"Stage Classification Accuracy: {metrics['accuracy']:.2f}%")
    print(f"Stage F1 Score: {metrics['f1_score']:.4f}")
    print(f"Health MAE: {metrics['health_mae']:.2f}")
    print(f"Health RMSE: {metrics['health_rmse']:.2f}")
    print(f"Health Classification Accuracy: {metrics['health_accuracy']:.2f}%")
    print("="*60)
    print(f"\nResults saved to {save_dir}/")
    
    return metrics