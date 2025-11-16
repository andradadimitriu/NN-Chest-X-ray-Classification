import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm


class Trainer:
    def __init__(self, model, criterion, optimizer, device):
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'train_f1': [],
            'val_loss': [],
            'val_acc': [],
            'val_f1': []
        }
    
    def train_epoch(self, dataloader):
        """Train for one epoch - Multi-label version"""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        all_preds = []
        all_labels = []
        
        for images, labels in tqdm(dataloader, desc="Training"):
            images, labels = images.to(self.device), labels.to(self.device)
            
            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()
            
            running_loss += loss.item()
            
            # Multi-label metrics: Apply sigmoid and threshold at 0.5
            predicted = (torch.sigmoid(outputs) > 0.5).float()
            
            # Hamming accuracy (average per-label accuracy)
            correct += (predicted == labels).float().mean().item() * labels.size(0)
            total += labels.size(0)
            
            # Collect predictions for F1 calculation
            all_preds.append(predicted.cpu().detach().numpy())
            all_labels.append(labels.cpu().numpy())
        
        # Concatenate all predictions and labels
        all_preds = np.vstack(all_preds) if all_preds else np.array([])
        all_labels = np.vstack(all_labels) if all_labels else np.array([])
        
        epoch_loss = running_loss / len(dataloader)
        epoch_acc = 100 * correct / total  # Hamming accuracy
        
        # Calculate F1 score (sample-averaged)
        epsilon = 1e-7
        tp = (all_preds * all_labels).sum(axis=1)
        fp = (all_preds * (1 - all_labels)).sum(axis=1)
        fn = ((1 - all_preds) * all_labels).sum(axis=1)
        
        precision = tp / (tp + fp + epsilon)
        recall = tp / (tp + fn + epsilon)
        f1_per_sample = 2 * (precision * recall) / (precision + recall + epsilon)
        epoch_f1 = 100 * f1_per_sample.mean()
        
        return epoch_loss, epoch_acc, epoch_f1
    
    def validate(self, dataloader):
        """Validate the model - Multi-label version"""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for images, labels in tqdm(dataloader, desc="Validating"):
                images, labels = images.to(self.device), labels.to(self.device)
                
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                
                running_loss += loss.item()
                
                # Multi-label predictions: Apply sigmoid and threshold at 0.5
                predicted = (torch.sigmoid(outputs) > 0.5).float()
                
                # Hamming accuracy (average per-label accuracy)
                correct += (predicted == labels).float().mean().item() * labels.size(0)
                total += labels.size(0)
                
                all_preds.append(predicted.cpu().numpy())
                all_labels.append(labels.cpu().numpy())
        
        # Concatenate all predictions and labels
        all_preds = np.vstack(all_preds) if all_preds else np.array([])
        all_labels = np.vstack(all_labels) if all_labels else np.array([])
        
        epoch_loss = running_loss / len(dataloader)
        epoch_acc = 100 * correct / total
        
        # Calculate F1 score (sample-averaged)
        # For each sample, compute F1, then average across samples
        epsilon = 1e-7  # Avoid division by zero
        tp = (all_preds * all_labels).sum(axis=1)  # True positives per sample
        fp = (all_preds * (1 - all_labels)).sum(axis=1)  # False positives per sample
        fn = ((1 - all_preds) * all_labels).sum(axis=1)  # False negatives per sample
        
        precision = tp / (tp + fp + epsilon)
        recall = tp / (tp + fn + epsilon)
        f1_per_sample = 2 * (precision * recall) / (precision + recall + epsilon)
        epoch_f1 = 100 * f1_per_sample.mean()  # Average F1 across samples
        
        return epoch_loss, epoch_acc, epoch_f1, all_preds, all_labels
    
    def train_model(self, train_loader, test_loader, epochs, save_path='best_model.pth'):
        """Train the model for multiple epochs"""
        print("\nStarting training...")
        
        for epoch in range(epochs):
            print(f"\nEpoch {epoch+1}/{epochs}")
            
            # Train
            train_loss, train_acc, train_f1 = self.train_epoch(train_loader)
            
            # Validate
            test_loss, test_acc, test_f1, _, _ = self.validate(test_loader)
            
            # Save history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['train_f1'].append(train_f1)
            self.history['val_loss'].append(test_loss)
            self.history['val_acc'].append(test_acc)
            self.history['val_f1'].append(test_f1)
            
            print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, Train F1: {train_f1:.2f}%")
            print(f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.2f}%, Test F1: {test_f1:.2f}%")
            
            # Save model after each epoch
            torch.save(self.model.state_dict(), save_path)
        
        print(f"Training completed! Model saved to {save_path}")
        return self.history
