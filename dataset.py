import os
import random
import cv2
import pandas as pd
import torch
from torch.utils.data import Dataset

def to_tensor_and_normalize(img):
    """Converts a (H, W, C) numpy array in range [0, 255] to a normalized PyTorch tensor."""
    img_t = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return (img_t - mean) / std

class NIHPretrainDataset(Dataset):
    """NIH ChestX-ray14 dataset for self-supervised pretraining (unlabeled)."""
    def __init__(self, csv_file, img_dir, transform=None):
        self.img_dir = img_dir
        self.transform = transform
        
        df = pd.read_csv(csv_file)
        self.image_paths = df['Image Index'].values

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_name = self.image_paths[idx]
        img_path = os.path.join(self.img_dir, img_name)
        
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Image not found at {img_path}")
            
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

        if self.transform is not None:
            aug = self.transform(img)
            if isinstance(aug, tuple):
                return to_tensor_and_normalize(aug[0]), to_tensor_and_normalize(aug[1])
            return to_tensor_and_normalize(aug)

        return to_tensor_and_normalize(img)

class KaggleChestXrayDataset(Dataset):
    """Kaggle Chest X-Ray dataset for downstream supervised training/evaluation."""
    def __init__(self, root_dir, split="train", transform=None, label_fraction=1.0, seed=42):
        self.root_dir = os.path.join(root_dir, split)
        self.transform = transform
        self.samples = []

        for label_name, label_val in [("NORMAL", 0), ("PNEUMONIA", 1)]:
            class_dir = os.path.join(self.root_dir, label_name)
            if not os.path.isdir(class_dir):
                continue
            for fname in os.listdir(class_dir):
                if fname.lower().endswith(('.png', '.jpg', '.jpeg')):
                    self.samples.append((os.path.join(class_dir, fname), label_val))

        self.samples.sort(key=lambda x: x[0])

        if label_fraction < 1.0:
            random.seed(seed)
            random.shuffle(self.samples)
            normals = [s for s in self.samples if s[1] == 0]
            pneumonias = [s for s in self.samples if s[1] == 1]
            
            num_normals = max(1, int(len(normals) * label_fraction))
            num_pneumonias = max(1, int(len(pneumonias) * label_fraction))
            
            self.samples = normals[:num_normals] + pneumonias[:num_pneumonias]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Image not found at {img_path}")
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

        if self.transform is not None:
            aug = self.transform(img)
            if isinstance(aug, tuple):
                return to_tensor_and_normalize(aug[0]), label
            return to_tensor_and_normalize(aug), label

        return to_tensor_and_normalize(img), label

class CheXpertDataset(Dataset):
    """CheXpert dataset for out-of-distribution (OOD) testing."""
    def __init__(self, csv_file, root_dir, transform=None, uncertainty_strategy="zeros"):
        self.root_dir = root_dir
        self.transform = transform
        
        df = pd.read_csv(csv_file)
        df = df[df['Frontal/Lateral'] == 'Frontal']
        
        self.samples = []
        for _, row in df.iterrows():
            img_rel_path = row['Path']
            if img_rel_path.startswith("CheXpert-v1.0-small/") and os.path.basename(self.root_dir) == "CheXpert-v1.0-small":
                img_path = os.path.join(os.path.dirname(self.root_dir), img_rel_path)
            else:
                img_path = os.path.join(self.root_dir, img_rel_path)
            
            label = row['Pneumonia']
            if pd.isna(label):
                label = 0.0
            elif label == -1.0:
                label = 1.0 if uncertainty_strategy == "ones" else 0.0
                
            self.samples.append((img_path, int(label)))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Image not found at {img_path}")
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

        if self.transform is not None:
            aug = self.transform(img)
            if isinstance(aug, tuple):
                return to_tensor_and_normalize(aug[0]), label
            return to_tensor_and_normalize(aug), label

        return to_tensor_and_normalize(img), label
