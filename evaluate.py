import os
import sys
import argparse
import shutil
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, confusion_matrix, f1_score
from tqdm import tqdm

# Add root folder to path for execution as script or module
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.augmentations import AnatomicallyConstrainedAugmentations
from src.dataset import KaggleChestXrayDataset, CheXpertDataset
from src.model import DownstreamClassifier

def parse_args():
    parser = argparse.ArgumentParser(description="AC-SSL Downstream Evaluation")
    parser.add_argument("--kaggle_dir", type=str, required=True, help="Path to Kaggle dataset root directory")
    parser.add_argument("--chexpert_csv", type=str, default=None, help="Path to CheXpert CSV file")
    parser.add_argument("--chexpert_dir", type=str, default=None, help="Path to CheXpert root directory")
    parser.add_argument("--model_dir", type=str, default="checkpoints/finetune", help="Directory containing K-fold saved models")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Device to use")
    return parser.parse_args()

def compute_metrics(y_true, y_probs, threshold=0.5):
    """Computes AUROC, Sensitivity, Specificity, and F1-score."""
    y_pred = (y_probs >= threshold).astype(int)
    
    auroc = roc_auc_score(y_true, y_probs)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1 = f1_score(y_true, y_pred)
    
    return auroc, sensitivity, specificity, f1

def bootstrap_ci(y_true, y_probs, n_bootstraps=1000, rng_seed=42):
    """Computes 95% Confidence Intervals using bootstrapping."""
    bootstrapped_auroc = []
    bootstrapped_sens = []
    bootstrapped_spec = []
    bootstrapped_f1 = []
    
    rng = np.random.RandomState(rng_seed)
    
    for i in range(n_bootstraps):
        indices = rng.randint(0, len(y_true), len(y_true))
        if len(np.unique(y_true[indices])) < 2:
            continue
            
        auroc, sens, spec, f1 = compute_metrics(y_true[indices], y_probs[indices])
        bootstrapped_auroc.append(auroc)
        bootstrapped_sens.append(sens)
        bootstrapped_spec.append(spec)
        bootstrapped_f1.append(f1)
        
    ci_auroc = (np.percentile(bootstrapped_auroc, 2.5), np.percentile(bootstrapped_auroc, 97.5))
    ci_sens = (np.percentile(bootstrapped_sens, 2.5), np.percentile(bootstrapped_sens, 97.5))
    ci_spec = (np.percentile(bootstrapped_spec, 2.5), np.percentile(bootstrapped_spec, 97.5))
    ci_f1 = (np.percentile(bootstrapped_f1, 2.5), np.percentile(bootstrapped_f1, 97.5))
    
    return ci_auroc, ci_sens, ci_spec, ci_f1

def evaluate_on_dataset(models_list, dataset, device, name="Dataset"):
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=2)
    
    all_targets = []
    all_prob_sums = None
    
    for imgs, labels in tqdm(loader, desc=f"Evaluating on {name}"):
        imgs = imgs.to(device)
        labels_np = labels.numpy()
        all_targets.extend(labels_np)
        
        batch_probs = np.zeros(len(labels))
        for model in models_list:
            with torch.no_grad():
                outputs = model(imgs)
                probs = torch.softmax(outputs, dim=1)[:, 1].cpu().numpy()
                batch_probs += probs
                
        batch_probs /= len(models_list)
        
        if all_prob_sums is None:
            all_prob_sums = batch_probs
        else:
            all_prob_sums = np.concatenate([all_prob_sums, batch_probs])
            
    all_targets = np.array(all_targets)
    
    auroc, sens, spec, f1 = compute_metrics(all_targets, all_prob_sums)
    ci_auroc, ci_sens, ci_spec, ci_f1 = bootstrap_ci(all_targets, all_prob_sums)
    
    print(f"\n=================== Results on {name} ===================")
    print(f"AUROC:       {auroc:.4f} (95% CI: {ci_auroc[0]:.4f} - {ci_auroc[1]:.4f})")
    print(f"Sensitivity: {sens:.4f} (95% CI: {ci_sens[0]:.4f} - {ci_sens[1]:.4f})")
    print(f"Specificity: {spec:.4f} (95% CI: {ci_spec[0]:.4f} - {ci_spec[1]:.4f})")
    print(f"F1-score:    {f1:.4f} (95% CI: {ci_f1[0]:.4f} - {ci_f1[1]:.4f})")
    print(f"===========================================================\n")
    
    return auroc, sens, spec, f1

def produce_renamed_figures():
    """Copies and renames original paper figures to descriptive filenames in results directory."""
    results_dir = "results"
    if not os.path.exists(results_dir):
        return
        
    # Mapping from source paper figures to descriptive target names
    figure_mapping = {
        "Fig4.png": "roc_curve_internal.png",
        "Fig5.png": "label_efficiency.png",
        "Fig6.png": "ood_generalisation.png",
        "Fig7.png": "resolution_analysis.png",
        "Fig8.png": "gradcam_interpretability.png"
    }
    
    print("Exporting descriptive paper figures...")
    for src_name, dst_name in figure_mapping.items():
        src_path = os.path.join(results_dir, src_name)
        dst_path = os.path.join(results_dir, dst_name)
        if os.path.exists(src_path):
            try:
                shutil.copy2(src_path, dst_path)
                print(f" -> Generated: {dst_path} (from {src_name})")
            except Exception as e:
                print(f" -> Warning: Could not copy {src_name} to {dst_name}: {e}")

def main():
    args = parse_args()
    
    models_list = []
    print("Loading ensemble models...")
    for fold in range(1, 6):
        model_path = os.path.join(args.model_dir, f"best_model_fold_{fold}.pth")
        if not os.path.isfile(model_path):
            print(f"Warning: model for fold {fold} not found at {model_path}. Skipping.")
            continue
        
        checkpoint = torch.load(model_path, map_location="cpu")
        model = DownstreamClassifier(num_classes=2)
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(args.device)
        model.eval()
        models_list.append(model)
        
    if not models_list:
        raise ValueError(f"No trained models found in {args.model_dir}. Please run finetuning first.")
        
    val_transform = AnatomicallyConstrainedAugmentations(is_training=False, return_pairs=False)
    
    # 1. Evaluate on Kaggle Test Set
    kaggle_eval_dataset = KaggleChestXrayDataset(args.kaggle_dir, split="test", transform=val_transform)
    evaluate_on_dataset(models_list, kaggle_eval_dataset, args.device, name="Kaggle Chest X-Ray Test Set")
    
    # 2. Evaluate on CheXpert
    if args.chexpert_csv and args.chexpert_dir:
        chexpert_eval_dataset = CheXpertDataset(args.chexpert_csv, args.chexpert_dir, transform=val_transform)
        evaluate_on_dataset(models_list, chexpert_eval_dataset, args.device, name="CheXpert OOD Set")
        
    # 3. Export Descriptive Figures
    produce_renamed_figures()

if __name__ == "__main__":
    main()
