import os
import sys
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

# Add root folder to path for execution as script or module
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.augmentations import AnatomicallyConstrainedAugmentations
from src.dataset import NIHPretrainDataset
from src.model import MoCoV2

def parse_args():
    parser = argparse.ArgumentParser(description="AC-SSL MoCo-v2 Pre-training")
    parser.add_argument("--csv_file", type=str, required=True, help="Path to NIH ChestX-ray14 CSV file")
    parser.add_argument("--img_dir", type=str, required=True, help="Path to NIH ChestX-ray14 images directory")
    parser.add_argument("--epochs", type=int, default=80, help="Number of pre-training epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="Weight decay")
    parser.add_argument("--queue_size", type=int, default=4096, help="MoCo negative queue size")
    parser.add_argument("--save_path", type=str, default="checkpoints/ac_ssl_pretrain.pth", help="Checkpoint save path")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Device to use")
    return parser.parse_args()

def main():
    args = parse_args()
    
    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)
    
    # Configure pretraining to return image pairs for contrastive learning
    train_transform = AnatomicallyConstrainedAugmentations(is_training=True, return_pairs=True)
    dataset = NIHPretrainDataset(args.csv_file, args.img_dir, transform=train_transform)
    loader = DataLoader(
        dataset, 
        batch_size=args.batch_size, 
        shuffle=True, 
        num_workers=2, 
        pin_memory=True, 
        drop_last=True
    )
    
    print(f"Loaded pretraining dataset with {len(dataset)} images.")
    
    model = MoCoV2(dim=256, K=args.queue_size).to(args.device)
    
    criterion = nn.CrossEntropyLoss().to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    
    model.train()
    for epoch in range(1, args.epochs + 1):
        total_loss = 0.0
        progress_bar = tqdm(loader, desc=f"Epoch {epoch}/{args.epochs}")
        
        for batch_idx, (v1_t, v2_t) in enumerate(progress_bar):
            v1_t = v1_t.to(args.device)
            v2_t = v2_t.to(args.device)
            
            logits, targets = model(v1_t, v2_t)
            loss = criterion(logits, targets)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            progress_bar.set_postfix({"loss": f"{loss.item():.4f}"})
            
        scheduler.step()
        avg_loss = total_loss / len(loader)
        print(f"Epoch {epoch} finished with average loss: {avg_loss:.4f}")
        
        checkpoint = {
            'epoch': epoch,
            'state_dict': model.state_dict(),
            'encoder_q_state_dict': model.encoder_q.state_dict(),
            'optimizer': optimizer.state_dict(),
        }
        torch.save(checkpoint, args.save_path)
        print(f"Saved checkpoint to {args.save_path}")

if __name__ == "__main__":
    main()
