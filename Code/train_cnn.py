import os
import argparse
from collections import Counter
import numpy as np

import sys

# Monkey-patch legacy NumPy types and modules removed/shifted in newer versions
if not hasattr(np, 'long'):
    np.long = np.int64
if not hasattr(np, 'ulong'):
    np.ulong = np.uint64
if not hasattr(np, 'int'):
    np.int = int
if not hasattr(np, 'float'):
    np.float = float
if not hasattr(np, 'bool'):
    np.bool = bool

# Direct numpy.exceptions to legacy targets if missing (for scikit-learn compatibility)
try:
    import numpy.exceptions as np_exc
except ImportError:
    import types
    np_exc = types.ModuleType('numpy.exceptions')
    sys.modules['numpy.exceptions'] = np_exc

if not hasattr(np_exc, 'RankWarning'):
    np_exc.RankWarning = np.RankWarning

import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from src.features import get_dataset_files, EMOTIONS
from src.dataset import SpeechSpectrogramDataset, EMOTION_TO_IDX
from src.model import ResNetEmotionClassifier

def main():
    parser = argparse.ArgumentParser(description="Train 2D CNN Speech Emotion Recognition Model")
    parser.add_argument("--epochs", type=int, default=30, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size for training")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    args = parser.parse_args()

    print("=== Starting 2D CNN (ResNet-18) Training Pipeline ===")
    
    # 1. Device configuration (MPS for Apple Silicon, CUDA for GPU, otherwise CPU)
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Using Hardware Acceleration: Apple Silicon (MPS)")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print("Using Hardware Acceleration: CUDA (NVIDIA)")
    else:
        device = torch.device("cpu")
        print("Using Device: CPU")

    # 2. Scan and prepare files (dynamically resolve path relative to script)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    audio_dir = os.path.join(script_dir, "../audio")
    
    if not os.path.exists(audio_dir):
        audio_dir = os.path.join(script_dir, "audio")
        if not os.path.exists(audio_dir):
            print(f"Error: audio directory not found. Expected it at {os.path.join(script_dir, '../audio')}")
            return
        
    dataset_files = get_dataset_files(audio_dir)
    print(f"Found {len(dataset_files)} WAV files.")

    if len(dataset_files) == 0:
        print("Error: No WAV files found. Cannot proceed with CNN training.")
        return

    # 3. Stratified Train/Test split (80/20) with same seed (42) as classical ML
    files, emotions = zip(*dataset_files)
    train_files, test_files, train_emotions, test_emotions = train_test_split(
        files, emotions, test_size=0.20, stratify=emotions, random_state=42
    )
    
    train_pairs = list(zip(train_files, train_emotions))
    test_pairs = list(zip(test_files, test_emotions))
    print(f"Train samples: {len(train_pairs)}, Test samples: {len(test_pairs)}")

    # 4. Compute class weights for loss function to address class imbalance
    train_indices = [EMOTION_TO_IDX[emo] for emo in train_emotions]
    counts = Counter(train_indices)
    weights = [0.0] * len(EMOTIONS)
    for idx in range(len(EMOTIONS)):
        count = counts.get(idx, 1)
        weights[idx] = len(train_indices) / (len(EMOTIONS) * count)
        
    class_weights = torch.FloatTensor(weights).to(device)
    print(f"Computed Class Weights: {weights}")

    # 5. Create PyTorch datasets and dataloaders
    train_dataset = SpeechSpectrogramDataset(train_pairs, augment=True)
    test_dataset = SpeechSpectrogramDataset(test_pairs, augment=False)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    # 6. Initialize model
    print("Initializing Transfer Learning ResNet-18 model...")
    model = ResNetEmotionClassifier(num_classes=len(EMOTIONS), pretrained=True)
    model = model.to(device)

    # 7. Optimizer, Loss, and Scheduler
    # Only optimize parameters that require gradients (classifier head + BatchNorms + adapted conv1)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.AdamW(trainable_params, lr=args.lr, weight_decay=1e-3)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # 8. Training loop
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_loss = float("inf")
    best_val_acc = 0.0
    
    models_dir = os.path.join(script_dir, "models")
    os.makedirs(models_dir, exist_ok=True)
    model_save_path = os.path.join(models_dir, "best_cnn_model.pth")

    for epoch in range(1, args.epochs + 1):
        # Training Phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            train_total += targets.size(0)
            train_correct += predicted.eq(targets).sum().item()
            
        train_loss = train_loss / train_total
        train_acc = train_correct / train_total
        
        # Validation Phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for inputs, targets in test_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                
                val_loss += loss.item() * inputs.size(0)
                _, predicted = outputs.max(1)
                val_total += targets.size(0)
                val_correct += predicted.eq(targets).sum().item()
                
        val_loss = val_loss / val_total
        val_acc = val_correct / val_total
        
        # Step LR scheduler
        scheduler.step()
        
        # Save metrics
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        
        print(f"Epoch [{epoch:02d}/{args.epochs:02d}] "
              f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} || "
              f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")
        
        # Save the best model based on validation loss
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            torch.save(model.state_dict(), model_save_path)
            print(f"--> Saved new best model checkpoint (Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f})")

    print(f"\nTraining completed! Best Validation Accuracy: {best_val_acc:.4f} (Val Loss: {best_val_loss:.4f})")
    
    # 9. Plot and save training history curves
    plt.figure(figsize=(12, 5))
    
    # Loss Curve
    plt.subplot(1, 2, 1)
    plt.plot(range(1, args.epochs + 1), history["train_loss"], label="Train Loss", color="blue")
    plt.plot(range(1, args.epochs + 1), history["val_loss"], label="Val Loss", color="red")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Loss Curves")
    plt.legend()
    plt.grid(True)
    
    # Accuracy Curve
    plt.subplot(1, 2, 2)
    plt.plot(range(1, args.epochs + 1), history["train_acc"], label="Train Acc", color="blue")
    plt.plot(range(1, args.epochs + 1), history["val_acc"], label="Val Acc", color="red")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Accuracy Curves")
    plt.legend()
    plt.grid(True)
    
    curves_path = os.path.join(models_dir, "cnn_training_curves.png")
    plt.tight_layout()
    plt.savefig(curves_path)
    plt.close()
    print(f"Saved training curves to {curves_path}")
    print("=== 2D CNN Pipeline Completed Successfully ===")

if __name__ == "__main__":
    main()
