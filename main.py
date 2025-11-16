import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms, models
import pandas as pd
import numpy as np
import json
import os
from pathlib import Path
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns

from dataset import ChestXrayDataset
from model import ChestXrayCNN
from trainer import Trainer
from visualization import plot_training_history, plot_confusion_matrix
BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 0.001
IMG_SIZE = 224

# Paths
CSV_PATH = "archive/indiana_reports.csv"
IMAGES_DIR = "archive/images/images_normalized"
CODES_JSON = "codes.json"

# Data preparation
def prepare_data(csv_path, images_dir, codes_json_path):
    """Prepare data from CSV and match with images - Multi-label version"""
    
    # Load codes mapping
    with open(codes_json_path, 'r') as f:
        codes = json.load(f)
    
    # Load CSV
    df = pd.read_csv(csv_path)
    
    # First pass: collect all image-condition pairs
    image_to_conditions = {}  # Maps image path to set of condition labels
    
    images_path = Path(images_dir)
    
    # Process each row
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Processing images"):
        uid = row['uid']
        mesh = row['MeSH']
        
        # Find image files for this uid
        matching_images = list(images_path.glob(f"{uid}_*.png"))
        
        if matching_images and pd.notna(mesh):
            # Get all condition codes for this patient
            conditions = mesh.split(';')
            
            # Collect valid condition labels (convert strings to numeric labels)
            condition_labels = []
            for condition in conditions:
                if condition in codes:
                    condition_labels.append(codes[condition])
            
            if condition_labels:
                # Add each image with all its conditions
                for img_path in matching_images:
                    img_path_str = str(img_path)
                    if img_path_str not in image_to_conditions:
                        image_to_conditions[img_path_str] = set()
                    image_to_conditions[img_path_str].update(condition_labels)
    
    # Filter out classes with too few samples
    label_counts = {}
    for conditions_set in image_to_conditions.values():
        for label in conditions_set:
            label_counts[label] = label_counts.get(label, 0) + 1
    
    # CRITICAL: Keep only top N most common classes (1546 is too many!)
    MIN_SAMPLES = 50  # Only keep classes with at least 50 samples
    valid_classes = [label for label, count in label_counts.items() if count >= MIN_SAMPLES]
    
    # Sort by frequency (most common first) and take top 50-100 classes
    valid_classes = sorted(valid_classes, key=lambda x: label_counts[x], reverse=True)[:100]
    
    print(f"Filtered to top {len(valid_classes)} classes (min {MIN_SAMPLES} samples each)")
    print(f"Most common class has {label_counts[valid_classes[0]]} samples")
    print(f"Least common kept class has {label_counts[valid_classes[-1]]} samples")
    
    # Create label mapping
    label_mapping = {old_label: new_label for new_label, old_label in enumerate(valid_classes)}
    
    # Filter images and create multi-label binary vectors
    image_paths = []
    labels = []
    
    for img_path, conditions_set in image_to_conditions.items():
        # Only keep conditions that are in valid_classes
        valid_conditions = [label_mapping[label] for label in conditions_set if label in label_mapping]
        
        if valid_conditions:  # Only include if at least one valid condition
            # Create binary vector
            label_vector = np.zeros(len(valid_classes), dtype=np.float32)
            for condition_idx in valid_conditions:
                label_vector[condition_idx] = 1.0
            
            image_paths.append(img_path)
            labels.append(label_vector)
    
    return image_paths, labels, len(valid_classes)


# Main training script
def main():
    
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print('Using device:', device)
    
    # Prepare data
    print("Loading and preparing data...")
    image_paths, labels, num_classes = prepare_data(CSV_PATH, IMAGES_DIR, CODES_JSON)
    
    print(f"Total images: {len(image_paths)}")
    print(f"Total classes: {num_classes}")
    
    # Calculate average labels per image
    labels_array = np.array(labels)
    avg_labels = labels_array.sum(axis=1).mean()
    print(f"Average conditions per image: {avg_labels:.2f}")
    
    # Calculate positive class weights for weighted loss
    # Weight for positive class = number of negatives / number of positives
    pos_counts = labels_array.sum(axis=0)  # Count of positives per class
    neg_counts = len(labels_array) - pos_counts  # Count of negatives per class
    pos_weight = neg_counts / (pos_counts + 1e-5)  # Add small value to avoid division by zero
    
    # Use moderate weighting - too aggressive causes instability
    pos_weight = np.sqrt(pos_weight)  # Square root to dampen extreme values
    pos_weight = np.clip(pos_weight, 2.0, 20.0)  # More conservative range
    print(f"Positive weight range: [{pos_weight.min():.2f}, {pos_weight.max():.2f}]")
    print(f"Mean positive weight: {pos_weight.mean():.2f}")
    
    # Split data into train and test only (80/20 split)
    # Note: Cannot use stratify with multi-label classification
    X_train, X_test, y_train, y_test = train_test_split(
        image_paths, labels, test_size=0.2, random_state=42
    )
    
    print(f"Train: {len(X_train)}, Test: {len(X_test)}")
    
    # Data transforms
    # Using dataset-specific normalization computed from Indiana University chest X-rays
    # Dataset-specific normalization computed from Indiana University chest X-rays
    
    # computed in compute_stats.py
    MEAN = [0.578, 0.578, 0.578]
    STD = [0.256, 0.256, 0.256]
    
    train_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        # computed in compute_stats.py
        transforms.Normalize(mean=MEAN, std=STD)
    ])
    
    test_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD)
    ])
    
    # Create datasets
    train_dataset = ChestXrayDataset(X_train, y_train, transform=train_transform)
    test_dataset = ChestXrayDataset(X_test, y_test, transform=test_transform)
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
    
    # Create model
    model = ChestXrayCNN(num_classes).to(device)
    
    # Loss and optimizer for multi-label classification
    # Use weighted BCE loss - penalizes missing diseases (false negatives) more heavily
    pos_weight_tensor = torch.tensor(pos_weight, dtype=torch.float32).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # Create trainer and train model
    trainer = Trainer(model, criterion, optimizer, device)
    trainer.train_model(train_loader, test_loader, EPOCHS, 'best_model.pth')
    
    # Load best model for testing
    model.load_state_dict(torch.load('best_model.pth', weights_only=True))
    

    print("\nEvaluating on test set...")
    test_loss, test_acc, test_f1, test_preds, test_labels = trainer.validate(test_loader)
    print(f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.2f}%, Test F1: {test_f1:.2f}%")
    
    # Visualize results
    
    plot_training_history(trainer.history, save_path='training_history.png')
    plot_confusion_matrix(test_labels, test_preds, num_classes=20, save_path='confusion_matrix.png')
    
    print("\nTraining completed!")


if __name__ == "__main__":
    main()
