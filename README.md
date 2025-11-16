# Chest X-ray Classification with CNN

This project trains a Convolutional Neural Network (CNN) to classify chest X-ray images based on medical conditions from the Indiana University dataset.

## Dataset Structure

- **CSV File**: `archive/indiana_reports.csv` - Contains patient data with MeSH codes for conditions
- **Images**: `archive/images/images_normalized/` - Normalized chest X-ray images
- **Labels**: `codes.json` - Mapping of condition names to numeric class labels

The dataset contains 1681 unique medical conditions/labels extracted from the MeSH (Medical Subject Headings) codes.

## Model Architecture

The CNN consists of:

- 4 Convolutional blocks (32, 64, 128, 256 filters)
- Batch normalization and ReLU activations
- Max pooling layers
- 3 Fully connected layers with dropout
- Input size: 224x224x3
- Output: Number of classes based on unique conditions

## Features

- **Data Augmentation**: Random horizontal flips, rotations, and color jittering
- **Train/Val/Test Split**: 70/15/15 split with stratification
- **Learning Rate Scheduling**: ReduceLROnPlateau
- **Model Checkpointing**: Saves best model based on validation accuracy
- **Visualization**: Training history plots and confusion matrix
- **Metrics**: Accuracy, loss tracking, and classification reports

## Usage

### Training the Model

```bash
python train_cnn.py
```

The script will:

1. Load and prepare the data from CSV and images
2. Create train/validation/test splits
3. Train the CNN for 50 epochs
4. Save the best model as `best_model.pth`
5. Generate visualization plots:
   - `training_history.png` - Loss and accuracy curves
   - `confusion_matrix.png` - Confusion matrix for top 20 classes

### Configuration

You can modify these parameters in `train_cnn.py`:

```python
BATCH_SIZE = 32          # Batch size for training
EPOCHS = 50              # Number of training epochs
LEARNING_RATE = 0.001    # Initial learning rate
IMG_SIZE = 224           # Input image size
```

## Requirements

All dependencies are already installed in the virtual environment:

- torch
- torchvision
- scikit-learn
- tqdm
- matplotlib
- seaborn
- Pillow
- numpy
- pandas

## Output

After training, you'll have:

- `best_model.pth` - Trained model weights
- `training_history.png` - Training/validation curves
- `confusion_matrix.png` - Performance visualization
- Console output with accuracy and loss metrics

## Notes

- The script uses GPU if available (CUDA), otherwise CPU
- Training time depends on hardware (GPU recommended)
- The model uses the first condition from each patient's MeSH codes
- Data augmentation helps prevent overfitting on medical images
- Batch normalization and dropout improve generalization

## Tips for Improvement

1. **Handle class imbalance**: Some conditions are rare - consider weighted loss
2. **Multi-label classification**: Patients often have multiple conditions
3. **Transfer learning**: Use pre-trained models (ResNet, DenseNet) for better performance
4. **Ensemble methods**: Combine multiple models for robust predictions
5. **Cross-validation**: For more reliable performance estimates
