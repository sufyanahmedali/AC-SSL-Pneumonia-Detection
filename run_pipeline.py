import os
import subprocess
import sys
import argparse

def run_cmd(cmd):
    print(f"\nExecuting: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=False, text=True)
    if result.returncode != 0:
        print(f"Error executing command: {' '.join(cmd)}")
        sys.exit(result.returncode)

def parse_args():
    parser = argparse.ArgumentParser(description="AC-SSL Pipeline Orchestrator")
    parser.add_argument("--nih_csv", type=str, required=True, help="Path to NIH ChestX-ray14 CSV file")
    parser.add_argument("--nih_dir", type=str, required=True, help="Path to NIH ChestX-ray14 images directory")
    parser.add_argument("--kaggle_dir", type=str, required=True, help="Path to Kaggle dataset root directory")
    parser.add_argument("--chexpert_csv", type=str, required=True, help="Path to CheXpert CSV file")
    parser.add_argument("--chexpert_dir", type=str, required=True, help="Path to CheXpert root directory")
    parser.add_argument("--gradcam_img", type=str, required=True, help="Path to test image for Grad-CAM visualization")
    return parser.parse_args()

def main():
    args = parse_args()
    
    print("--- Starting AC-SSL Reproduction Pipeline ---")
    
    # 1. Run Pre-training (MoCo-v2 on NIH dataset)
    run_cmd([
        sys.executable, "-m", "src.pretrain",
        "--csv_file", args.nih_csv,
        "--img_dir", args.nih_dir,
        "--epochs", "80",
        "--batch_size", "32",
        "--queue_size", "4096",
        "--save_path", "checkpoints/ac_ssl_pretrain.pth"
    ])
    
    # 2. Run Fine-Tuning (ResNet-50 5-fold CV on Kaggle dataset)
    run_cmd([
        sys.executable, "-m", "src.finetune",
        "--data_dir", args.kaggle_dir,
        "--pretrained_path", "checkpoints/ac_ssl_pretrain.pth",
        "--epochs", "20",
        "--batch_size", "32",
        "--save_dir", "checkpoints/finetune"
    ])
    
    # 3. Run Evaluation (On Kaggle test and CheXpert OOD sets, copies/renames Fig4-8)
    run_cmd([
        sys.executable, "-m", "src.evaluate",
        "--kaggle_dir", args.kaggle_dir,
        "--chexpert_csv", args.chexpert_csv,
        "--chexpert_dir", args.chexpert_dir,
        "--model_dir", "checkpoints/finetune"
    ])
    
    # 4. Run Interpretability (Grad-CAM output to results/gradcam_result.png)
    run_cmd([
        sys.executable, "-m", "src.interpretability",
        "--img_path", args.gradcam_img,
        "--model_path", "checkpoints/finetune/best_model_fold_1.pth",
        "--save_path", "results/gradcam_result.png"
    ])
    
    print("\nAC-SSL pipeline completed successfully!")

if __name__ == "__main__":
    main()
