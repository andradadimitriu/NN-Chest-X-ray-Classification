import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np
from tqdm import tqdm
from pathlib import Path
import pandas as pd
import json

# Paths
CSV_PATH = "archive/indiana_reports.csv"
IMAGES_DIR = "archive/images/images_normalized"
CODES_JSON = "codes.json"
IMG_SIZE = 224


def get_image_paths(csv_path, images_dir, codes_json_path):
    """Get all valid image paths"""
    with open(codes_json_path, 'r') as f:
        codes = json.load(f)
    
    df = pd.read_csv(csv_path)
    image_paths = []
    images_path = Path(images_dir)
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Finding images"):
        uid = row['uid']
        mesh = row['MeSH']
        
        matching_images = list(images_path.glob(f"{uid}_*.png"))
        
        if matching_images and pd.notna(mesh):
            conditions = mesh.split(';')
            first_condition = conditions[0]
            
            if first_condition in codes:
                for img_path in matching_images:
                    image_paths.append(str(img_path))
    
    return image_paths


def compute_mean_std(image_paths, img_size=224, sample_size=None):
    """
    Compute mean and std of the dataset.
    
    Args:
        image_paths: List of image paths
        img_size: Size to resize images to
        sample_size: If provided, only use a random sample of images
    """
    if sample_size and sample_size < len(image_paths):
        print(f"Using random sample of {sample_size} images")
        indices = np.random.choice(len(image_paths), sample_size, replace=False)
        image_paths = [image_paths[i] for i in indices]
    
    # Transform to resize and convert to tensor (no normalization yet)
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor()
    ])
    
    print("Computing mean and std...")
    means = []
    stds = []
    
    for img_path in tqdm(image_paths):
        try:
            img = Image.open(img_path).convert('RGB')
            img_tensor = transform(img)  # Shape: [3, H, W]
            
            # Compute mean and std per channel
            means.append(img_tensor.mean(dim=[1, 2]))  # [3]
            stds.append(img_tensor.std(dim=[1, 2]))    # [3]
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            continue
    
    # Stack and compute overall statistics
    means = torch.stack(means)  # [N, 3]
    stds = torch.stack(stds)    # [N, 3]
    
    mean = means.mean(dim=0).tolist()
    std = stds.mean(dim=0).tolist()
    
    return mean, std


if __name__ == "__main__":
    print("Loading image paths...")
    image_paths = get_image_paths(CSV_PATH, IMAGES_DIR, CODES_JSON)
    print(f"Found {len(image_paths)} images")
    
    # Compute statistics (use sample for faster computation)
    mean, std = compute_mean_std(image_paths, img_size=IMG_SIZE, sample_size=1000)
    
    print("\n" + "="*60)
    print("NORMALIZATION STATISTICS")
    print("="*60)
    print(f"Mean: {mean}")
    print(f"Std:  {std}")
    print("\nAdd these to your transforms.Normalize():")
    print(f"transforms.Normalize(mean={mean}, std={std})")
    print("="*60)
