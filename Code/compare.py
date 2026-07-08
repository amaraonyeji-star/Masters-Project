import os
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

import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, f1_score
import seaborn as sns

import torch
from torch.utils.data import DataLoader

from src.features import extract_features, get_dataset_files, EMOTIONS
from src.dataset import SpeechSpectrogramDataset, EMOTION_TO_IDX
from src.model import ResNetEmotionClassifier

def main():
    print("=== Starting Model Comparison Script ===")
    
    # 1. Device configuration
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"Device for CNN inference: {device}")

    # 2. Re-create the Train/Test Split (exact same seed 42) to isolate test set
    script_dir = os.path.dirname(os.path.abspath(__file__))
    audio_dir = os.path.join(script_dir, "../audio")
    
    if not os.path.exists(audio_dir):
        audio_dir = os.path.join(script_dir, "audio")
        if not os.path.exists(audio_dir):
            print(f"Error: audio directory not found. Expected it at {os.path.join(script_dir, '../audio')}")
            return

    dataset_files = get_dataset_files(audio_dir)
    if len(dataset_files) == 0:
        print("Error: No WAV files found in dataset directory.")
        return

    files, emotions = zip(*dataset_files)
    _, test_files, _, test_emotions = train_test_split(
        files, emotions, test_size=0.20, stratify=emotions, random_state=42
    )
    
    test_pairs = list(zip(test_files, test_emotions))
    print(f"Number of samples in shared test set: {len(test_pairs)}")

    # 3. Load Models
    print("\nChecking models...")
    models_dir = os.path.join(script_dir, "models")
    scaler_path = os.path.join(models_dir, "classic_scaler.joblib")
    classic_model_path = os.path.join(models_dir, "best_classic_model.joblib")
    cnn_model_path = os.path.join(models_dir, "best_cnn_model.pth")

    has_classic = os.path.exists(scaler_path) and os.path.exists(classic_model_path)
    has_cnn = os.path.exists(cnn_model_path)

    if not has_classic and not has_cnn:
        print("Error: Neither Classical ML nor PyTorch CNN models were found. Please train at least one first!")
        return

    classic_model = None
    classic_name = None
    if has_classic:
        scaler = joblib.load(scaler_path)
        classic_model = joblib.load(classic_model_path)
        classic_name = "SVM" if "SVC" in str(type(classic_model)) else "Random Forest"
        print(f"Loaded Classical ML model: {classic_name}")
    else:
        print("Warning: Classical ML model not found. Skipping SVM/RF evaluation.")

    cnn_model = None
    if has_cnn:
        cnn_model = ResNetEmotionClassifier(num_classes=len(EMOTIONS), pretrained=False)
        cnn_model.load_state_dict(torch.load(cnn_model_path, map_location=device))
        cnn_model = cnn_model.to(device)
        cnn_model.eval()
        print("Loaded Deep Learning CNN model (ResNet-18)")
    else:
        print("Warning: PyTorch CNN checkpoint not found. Skipping CNN evaluation.")

    # 4. Generate predictions for Classical ML
    classic_acc = None
    if has_classic:
        print("\nRunning Classical ML inference on test set...")
        X_test_classic = []
        y_test_classic = []
        
        for file_path, emotion in test_pairs:
            features = extract_features(file_path)
            if features is not None:
                X_test_classic.append(features)
                y_test_classic.append(emotion)
                
        X_test_classic = np.array(X_test_classic)
        X_test_classic_scaled = scaler.transform(X_test_classic)
        classic_preds = classic_model.predict(X_test_classic_scaled)
        
        classic_pred_indices = [EMOTION_TO_IDX[p] for p in classic_preds]
        y_test_classic_indices = [EMOTION_TO_IDX[t] for t in y_test_classic]
        
        classic_acc = accuracy_score(y_test_classic_indices, classic_pred_indices)
        classic_f1_macro = f1_score(y_test_classic_indices, classic_pred_indices, average='macro', zero_division=0)
        
        print(f"\n--- {classic_name} CLASSIFICATION REPORT (Accuracy: {classic_acc:.4f}) ---")
        print(classification_report(y_test_classic_indices, classic_pred_indices, target_names=EMOTIONS, zero_division=0))

    # 5. Generate predictions for PyTorch CNN
    cnn_acc = None
    if has_cnn:
        print("\nRunning CNN inference on test set...")
        cnn_test_dataset = SpeechSpectrogramDataset(test_pairs, augment=False)
        cnn_test_loader = DataLoader(cnn_test_dataset, batch_size=8, shuffle=False)
        
        cnn_preds = []
        y_test_cnn = []
        
        with torch.no_grad():
            for inputs, targets in cnn_test_loader:
                inputs = inputs.to(device)
                outputs = cnn_model(inputs)
                _, predicted = outputs.max(1)
                cnn_preds.extend(predicted.cpu().numpy())
                y_test_cnn.extend(targets.numpy())

        cnn_acc = accuracy_score(y_test_cnn, cnn_preds)
        cnn_f1_macro = f1_score(y_test_cnn, cnn_preds, average='macro', zero_division=0)
        
        print(f"\n--- ResNet-18 CLASSIFICATION REPORT (Accuracy: {cnn_acc:.4f}) ---")
        print(classification_report(y_test_cnn, cnn_preds, target_names=EMOTIONS, zero_division=0))

    # 6. Save performance comparison plots if BOTH models exist
    if has_classic and has_cnn:
        print("\nSaving comparative figures...")
        
        # 6.1 Confusion Matrices Side-by-Side
        fig, axes = plt.subplots(1, 2, figsize=(16, 7))
        
        # Classic CM
        cm_classic = confusion_matrix(y_test_classic_indices, classic_pred_indices)
        sns.heatmap(cm_classic, annot=True, fmt='d', cmap='Blues', xticklabels=EMOTIONS, yticklabels=EMOTIONS, ax=axes[0])
        axes[0].set_title(f"{classic_name} Confusion Matrix\nAccuracy: {classic_acc:.2%}", fontsize=14)
        axes[0].set_xlabel("Predicted Label")
        axes[0].set_ylabel("True Label")
        
        # CNN CM
        cm_cnn = confusion_matrix(y_test_cnn, cnn_preds)
        sns.heatmap(cm_cnn, annot=True, fmt='d', cmap='Oranges', xticklabels=EMOTIONS, yticklabels=EMOTIONS, ax=axes[1])
        axes[1].set_title(f"ResNet-18 CNN Confusion Matrix\nAccuracy: {cnn_acc:.2%}", fontsize=14)
        axes[1].set_xlabel("Predicted Label")
        axes[1].set_ylabel("True Label")
        
        plt.tight_layout()
        cm_path = os.path.join(models_dir, "confusion_matrices_comparison.png")
        plt.savefig(cm_path)
        plt.close()
        print(f"Saved confusion matrices comparison to {cm_path}")
        
        # 6.2 Model Performance Comparison Bar Chart
        metrics = ['Accuracy', 'Macro F1-Score']
        classic_scores = [classic_acc, classic_f1_macro]
        cnn_scores = [cnn_acc, cnn_f1_macro]
        
        x = np.arange(len(metrics))
        width = 0.35
        
        fig, ax = plt.subplots(figsize=(8, 6))
        rects1 = ax.bar(x - width/2, classic_scores, width, label=classic_name, color='#1f77b4')
        rects2 = ax.bar(x + width/2, cnn_scores, width, label='ResNet-18 (CNN)', color='#ff7f0e')
        
        ax.set_ylabel('Scores')
        ax.set_title('Performance Comparison: Classical ML vs. 2D CNN')
        ax.set_xticks(x)
        ax.set_xticklabels(metrics)
        ax.set_ylim(0, 1.1)
        ax.legend()
        ax.grid(axis='y', linestyle='--', alpha=0.7)
        
        # Add values on top of bars
        def autolabel(rects):
            for rect in rects:
                height = rect.get_height()
                ax.annotate(f'{height:.2%}',
                            xy=(rect.get_x() + rect.get_width() / 2, height),
                            xytext=(0, 3),
                            textcoords="offset points",
                            ha='center', va='bottom', fontsize=10)
                            
        autolabel(rects1)
        autolabel(rects2)
        
        comp_path = os.path.join(models_dir, "model_performance_comparison.png")
        plt.tight_layout()
        plt.savefig(comp_path)
        plt.close()
        print(f"Saved performance comparison chart to {comp_path}")
    else:
        print("\nNote: Comparative charts require both SVM/RF and CNN models to be trained. Skipping plots.")

    print("=== Comparative Pipeline Completed Successfully ===")

if __name__ == "__main__":
    main()
