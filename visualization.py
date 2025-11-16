import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import torch
from sklearn.metrics import confusion_matrix


def plot_training_history(history, save_path='training_history.png'):
    """
    Plot training loss, accuracy, and F1 score curves.
    
    Args:
        history: Dictionary with keys 'train_loss', 'train_acc', 'train_f1' (and optionally 'val_loss', 'val_acc', 'val_f1')
        save_path: Path to save the figure
    """
    has_validation = 'val_loss' in history and 'val_acc' in history
    has_f1 = 'train_f1' in history and 'val_f1' in history
    
    num_plots = 3 if has_f1 else 2
    plt.figure(figsize=(6 * num_plots, 4))
    
    # Plot loss
    plt.subplot(1, num_plots, 1)
    plt.plot(history['train_loss'], label='Train Loss')
    if has_validation:
        plt.plot(history['val_loss'], label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('Training Loss' if not has_validation else 'Training and Validation Loss')
    plt.grid(True, alpha=0.3)
    
    # Plot accuracy
    plt.subplot(1, num_plots, 2)
    plt.plot(history['train_acc'], label='Train Acc')
    if has_validation:
        plt.plot(history['val_acc'], label='Val Acc')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.title('Training Accuracy' if not has_validation else 'Training and Validation Accuracy')
    plt.grid(True, alpha=0.3)
    
    # Plot F1 score
    if has_f1:
        plt.subplot(1, num_plots, 3)
        plt.plot(history['train_f1'], label='')
        if has_validation:
            plt.plot(history['val_f1'], label='Val F1')
        plt.xlabel('Epoch')
        plt.ylabel('F1 Score (%)')
        plt.legend()
        plt.title('Training F1' if not has_validation else 'Training and Validation F1')
        plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Training history plot saved to {save_path}")


def plot_confusion_matrix(true_labels, predicted_labels, num_classes=20, save_path='confusion_matrix.png'):
    """
    Plot per-class metrics for multi-label classification.
    
    Args:
        true_labels: Ground truth binary labels (N x num_classes)
        predicted_labels: Predicted binary labels (N x num_classes)
        num_classes: Number of top classes to show
        save_path: Path to save the figure
    """
    # Convert to numpy if tensor
    if torch.is_tensor(true_labels):
        true_labels = true_labels.numpy()
    if torch.is_tensor(predicted_labels):
        predicted_labels = predicted_labels.numpy()
    
    # Calculate per-class metrics
    num_total_classes = true_labels.shape[1]
    
    # Find top N most common classes
    class_counts = true_labels.sum(axis=0)
    top_class_indices = np.argsort(class_counts)[-num_classes:]
    
    # Calculate precision, recall, F1 for top classes
    precisions = []
    recalls = []
    f1_scores = []
    
    for class_idx in top_class_indices:
        true_pos = ((true_labels[:, class_idx] == 1) & (predicted_labels[:, class_idx] == 1)).sum()
        false_pos = ((true_labels[:, class_idx] == 0) & (predicted_labels[:, class_idx] == 1)).sum()
        false_neg = ((true_labels[:, class_idx] == 1) & (predicted_labels[:, class_idx] == 0)).sum()
        
        precision = true_pos / (true_pos + false_pos) if (true_pos + false_pos) > 0 else 0
        recall = true_pos / (true_pos + false_neg) if (true_pos + false_neg) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1)
    
    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    x = np.arange(len(top_class_indices))
    width = 0.25
    
    # Bar plot of metrics
    ax1.bar(x - width, precisions, width, label='Precision', alpha=0.8)
    ax1.bar(x, recalls, width, label='Recall', alpha=0.8)
    ax1.bar(x + width, f1_scores, width, label='F1-Score', alpha=0.8)
    ax1.set_xlabel('Class Index')
    ax1.set_ylabel('Score')
    ax1.set_title(f'Per-Class Metrics (Top {num_classes} Classes)')
    ax1.set_xticks(x)
    ax1.set_xticklabels(top_class_indices, rotation=45)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Class frequency
    ax2.bar(x, class_counts[top_class_indices])
    ax2.set_xlabel('Class Index')
    ax2.set_ylabel('Frequency')
    ax2.set_title('Class Distribution')
    ax2.set_xticks(x)
    ax2.set_xticklabels(top_class_indices, rotation=45)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Multi-label metrics plot saved to {save_path}")
