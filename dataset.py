import torch
from torch.utils.data import Dataset
from PIL import Image


class ChestXrayDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')
        label = self.labels[idx]
        
        if self.transform:
            image = self.transform(image)
        
        # Convert label to tensor if it's a numpy array
        if not torch.is_tensor(label):
            label = torch.tensor(label, dtype=torch.float32)
        
        return image, label
