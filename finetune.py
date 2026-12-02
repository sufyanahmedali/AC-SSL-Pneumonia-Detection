import os
import sys
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.model_selection import KFold
from tqdm import tqdm

# Add root folder to path for execution as script or module
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.augmentations import AnatomicallyConstrainedAugmentations
from src.dataset import KaggleChestXrayDataset
from src.model import DownstreamClassifier

class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):
        BCE_loss = nn.functional.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-BCE_loss)
        focal_loss = self.alpha * (1 - pt)**self.gamma * BCE_loss
        return focal_loss.mean()

def get_weighted_sampler(dataset, indices):
    """Creates a weighted random sampler to balance classes within each batch."""
    targets = [dataset.samples[i][1] for i in indices]
    class_sample_count = np.array([len(np.where(targets == t)[0]) for t in np.unique(targets)])
    
    class_sample_count = np.clip(class_sample_count, 1, None)
    weight = 1. / class_sample_count
    samples_weight = np.array([weight[t] for t in targets])
    samples_weight = torch.from_numpy(samples_weight).double()
    sampler = WeightedRandomSampler(samples_weight, len(samples_weight))
    return sampler

class TransformedSubset(torch.utils.data.Dataset):
    """A wrapper for PyTorch datasets that allows applying split-specific transforms over indices."""
    def __init__(self, dataset, indices, transform):
        self.dataset = dataset
        self.indices = indices
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        orig_idx = self.indices[idx]
        old_transform = self.dataset.transform
        self.dataset.transform = self.transform
        data = self.dataset[orig_idx]
        self.dataset.transform = old_transform
        return data

def parse_args():
    parser = argparse.ArgumentParser(description="AC-SSL Downstream Fine-Tuning")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to Kaggle dataset root directory")
    parser.add_argument("--pretrained_path", type=str, default=None, help="Path to pre-trained MoCo-v2 backbone pth file")
    parser.add_argument("--imagenet", action="store_true", help="Initialize backbone with ImageNet weights instead of MoCo")
    parser.add_argument("--linear_probe", action="store_true", help="Freeze backbone parameters and train only FC head")
    parser.add_argument("--label_fraction", type=float, default=1.0, help="Fraction of training labels to use (e.g. 0.01, 0.1, 1.0)")
    parser.add_argument("--epochs", type=int, default=20, help="Number of fine-tuning epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--save_dir", type=str, default="checkpoints/finetune", help="Directory to save models")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Device to use")
    return parser.parse_args()

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    
    for imgs, labels in loader:
        imgs = imgs.to(device)
        labels = labels.to(device)
        
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item() * imgs.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
    return total_loss / total, correct / total

@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    
    for imgs, labels in loader:
        imgs = imgs.to(device)
        labels = labels.to(device)
        
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        
        total_loss += loss.item() * imgs.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
    return total_loss / total, correct / total

def main():
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)
    
    # Configure fine-tuning transform with return_pairs=False (since supervised training consumes single images)
    train_transform = AnatomicallyConstrainedAugmentations(is_training=True, return_pairs=False)
    val_transform = AnatomicallyConstrainedAugmentations(is_training=False, return_pairs=False)
    
    full_train_dataset = KaggleChestXrayDataset(args.data_dir, split="train", transform=None, label_fraction=args.label_fraction)
    print(f"Loaded Kaggle train dataset containing {len(full_train_dataset)} images.")
    
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    
    for fold, (train_indices, val_indices) in enumerate(kf.split(np.zeros(len(full_train_dataset)))):
        print(f"\n--- Training Fold {fold + 1}/5 ---")
        
        train_sub = TransformedSubset(full_train_dataset, train_indices, train_transform)
        val_sub = TransformedSubset(full_train_dataset, val_indices, val_transform)
        
        sampler = get_weighted_sampler(full_train_dataset, train_indices)
        
        train_loader = DataLoader(train_sub, batch_size=args.batch_size, sampler=sampler, num_workers=2)
        val_loader = DataLoader(val_sub, batch_size=args.batch_size, shuffle=False, num_workers=2)
        
        if args.imagenet:
            print("Using ImageNet weights...")
            import torchvision.models as models
            resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
            backbone = nn.Sequential(*list(resnet.children())[:-1])
        elif args.pretrained_path:
            print(f"Loading pretrained AC-SSL weights from {args.pretrained_path}...")
            import torchvision.models as models
            resnet = models.resnet50(weights=None)
            checkpoint = torch.load(args.pretrained_path, map_location="cpu")
            
            state_dict = checkpoint.get('encoder_q_state_dict', checkpoint.get('state_dict', {}))
            
            backbone_dict = {}
            for k, v in state_dict.items():
                if k.startswith('fc'):
                    continue
                new_key = k.replace('module.encoder_q.', '')
                new_key = new_key.replace('encoder_q.', '')
                backbone_dict[new_key] = v
                
            resnet.load_state_dict(backbone_dict, strict=False)
            backbone = nn.Sequential(*list(resnet.children())[:-1])
        else:
            print("Training backbone from scratch...")
            import torchvision.models as models
            resnet = models.resnet50(weights=None)
            backbone = nn.Sequential(*list(resnet.children())[:-1])

        model = DownstreamClassifier(pretrained_backbone=backbone, num_classes=2).to(args.device)
        
        if args.linear_probe:
            print("Freezing ResNet-50 backbone (linear probe mode)...")
            for param in model.backbone.parameters():
                param.requires_grad = False
        
        optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, weight_decay=1e-4)
        criterion = FocalLoss(alpha=0.25, gamma=2.0).to(args.device)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
        
        best_val_loss = float('inf')
        best_acc = 0.0
        
        for epoch in range(1, args.epochs + 1):
            train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, args.device)
            val_loss, val_acc = validate(model, val_loader, criterion, args.device)
            
            scheduler.step()
            
            print(f"Epoch {epoch:02d}/{args.epochs:02d} | Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}")
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_acc = val_acc
                fold_save_path = os.path.join(args.save_dir, f"best_model_fold_{fold + 1}.pth")
                torch.save({
                    'fold': fold + 1,
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'val_loss': val_loss,
                    'val_acc': val_acc
                }, fold_save_path)
                
        print(f"Fold {fold + 1} Best Validation Accuracy: {best_acc:.4f}")

if __name__ == "__main__":
    main()
