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
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

from src.features import extract_features, get_dataset_files, EMOTIONS

def main():
    print("=== Starting Classical ML Training Pipeline ===")
    
    # 1. Scan dataset (Resolve relative to current script directory)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    audio_dir = os.path.join(script_dir, "../audio")
    
    if not os.path.exists(audio_dir):
        # Fallback to local 'audio' folder just in case
        audio_dir = os.path.join(script_dir, "audio")
        if not os.path.exists(audio_dir):
            print(f"Error: audio directory not found. Expected it at {os.path.join(script_dir, '../audio')}")
            return
        
    print(f"Scanning audio directory: {audio_dir}...")
    dataset_files = get_dataset_files(audio_dir)
    print(f"Found {len(dataset_files)} WAV files across {len(EMOTIONS)} emotions.")
    
    # 2. Extract features
    print("Extracting acoustic features (MFCC, Chroma, Spectral Contrast, Tonnetz)...")
    X = []
    y = []
    
    for idx, (file_path, emotion) in enumerate(dataset_files):
        if idx % 10 == 0:
            print(f"Processing file {idx}/{len(dataset_files)}...")
        features = extract_features(file_path)
        if features is not None:
            X.append(features)
            y.append(emotion)
            
    X = np.array(X)
    y = np.array(y)
    print(f"Features extracted successfully. Shape: {X.shape}")
    
    # 3. Stratified Train/Test Split (80/20) with fixed seed for comparative reproducibility
    print("Performing stratified Train/Test split...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )
    print(f"Train set size: {X_train.shape[0]}, Test set size: {X_test.shape[0]}")
    
    # 4. Standardize Features
    print("Standardizing features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Save the scaler
    models_dir = os.path.join(script_dir, "models")
    os.makedirs(models_dir, exist_ok=True)
    scaler_path = os.path.join(models_dir, "classic_scaler.joblib")
    joblib.dump(scaler, scaler_path)
    print(f"Saved feature scaler to {scaler_path}")
    
    # 5. Train SVM with Hyperparameter Tuning (Grid Search)
    print("Tuning SVM hyper-parameters using Grid Search...")
    param_grid = {
        'C': [0.1, 1, 10, 100],
        'gamma': ['scale', 'auto', 0.001, 0.01, 0.1, 1],
        'kernel': ['linear', 'rbf', 'poly']
    }
    
    grid = GridSearchCV(
        SVC(class_weight='balanced', probability=True, random_state=42),
        param_grid,
        refit=True,
        cv=5,
        n_jobs=1
    )
    grid.fit(X_train_scaled, y_train)
    
    best_svm = grid.best_estimator_
    print(f"Best SVM Parameters: {grid.best_params_}")
    
    # Evaluate SVM
    y_pred_svm = best_svm.predict(X_test_scaled)
    svm_acc = accuracy_score(y_test, y_pred_svm)
    print(f"\n--- SVM Evaluation (Accuracy: {svm_acc:.4f}) ---")
    print(classification_report(y_test, y_pred_svm, target_names=EMOTIONS, zero_division=0))
    
    # 6. Train Random Forest for comparison
    print("Training Random Forest...")
    rf = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
    rf.fit(X_train_scaled, y_train)
    
    # Evaluate RF
    y_pred_rf = rf.predict(X_test_scaled)
    rf_acc = accuracy_score(y_test, y_pred_rf)
    print(f"\n--- Random Forest Evaluation (Accuracy: {rf_acc:.4f}) ---")
    print(classification_report(y_test, y_pred_rf, target_names=EMOTIONS, zero_division=0))
    
    # 7. Save the best model
    best_model = best_svm if svm_acc >= rf_acc else rf
    best_name = "SVM" if svm_acc >= rf_acc else "Random Forest"
    model_path = os.path.join(models_dir, "best_classic_model.joblib")
    
    joblib.dump(best_model, model_path)
    print(f"Saved the best classical model ({best_name}) to {model_path}")
    print("=== Classical ML Pipeline Completed Successfully ===")

if __name__ == "__main__":
    main()
