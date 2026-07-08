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
import soundfile as sf
from scipy.signal import resample
import torch
import torch.nn.functional as F
import gradio as gr

from src.features import extract_features, get_mel_filterbank, load_audio, EMOTIONS
from src.model import ResNetEmotionClassifier

# Determine script directory and resolve model paths
script_dir = os.path.dirname(os.path.abspath(__file__))
models_dir = os.path.join(script_dir, "models")

scaler_path = os.path.join(models_dir, "classic_scaler.joblib")
classic_model_path = os.path.join(models_dir, "best_classic_model.joblib")
cnn_model_path = os.path.join(models_dir, "best_cnn_model.pth")

# Device Configuration for CNN
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

# =============================================================================
# 1. CLASSICAL ML MODEL LOADING
# =============================================================================
scaler = None
classic_model = None
classic_name = "Classical Model (SVM)"

try:
    if os.path.exists(scaler_path) and os.path.exists(classic_model_path):
        scaler = joblib.load(scaler_path)
        classic_model = joblib.load(classic_model_path)
        classic_name = "SVM" if "SVC" in str(type(classic_model)) else "Random Forest"
        print(f"[Loaded] Classical ML Model: {classic_name}")
    else:
        print("[Warning] Classical model files not found. Classical predictions will be disabled.")
except Exception as e:
    print(f"[Error] Failed to load Classical ML model: {e}")
    print("[Warning] This is common if the model was serialized under a different NumPy version. Please re-run train_classic.py.")
    classic_model = None

def predict_classic(audio_path):
    """
    Inference function for Classical ML.
    """
    if classic_model is None or scaler is None:
        return {"Model Not Available": 1.0}, "Model Not Trained"
        
    try:
        # Extract features (MFCC, etc.) using robust feature extractor
        features = extract_features(audio_path)
        if features is None:
            return {"Error during feature extraction": 1.0}, "Error"
            
        # Standardize features
        features_scaled = scaler.transform(features.reshape(1, -1))
        
        # Get probability distributions
        probabilities = classic_model.predict_proba(features_scaled)[0]
        prediction = classic_model.predict(features_scaled)[0]
        
        # Return dict matching label -> prob
        prob_dict = {EMOTIONS[i]: float(probabilities[i]) for i in range(len(EMOTIONS))}
        return prob_dict, prediction
        
    except Exception as e:
        return {f"Error: {str(e)}": 1.0}, "Error during inference"


# =============================================================================
# 2. DEEP LEARNING MODEL LOADING (ResNet-18 CNN)
# =============================================================================
cnn_model = None

try:
    if os.path.exists(cnn_model_path):
        cnn_model = ResNetEmotionClassifier(num_classes=len(EMOTIONS), pretrained=False)
        # Load weights on CPU first to prevent direct MPS-mapping bugs
        cnn_model.load_state_dict(torch.load(cnn_model_path, map_location="cpu"))
        cnn_model = cnn_model.to(device)
        cnn_model.eval()
        print(f"[Loaded] Deep Learning CNN Model (ResNet-18) on {device}")
    else:
        print("[Warning] PyTorch CNN checkpoint not found. CNN predictions will be disabled.")
except Exception as e:
    print(f"[Error] Failed to load CNN model: {e}")
    cnn_model = None

def predict_cnn(audio_path):
    """
    Independent prediction function for PyTorch CNN.
    """
    if cnn_model is None:
        return {"Model Not Available": 1.0}, "CNN Model Not Trained"
        
    try:
        # Load audio using robust custom helper
        target_sr = 22050
        y, _ = load_audio(audio_path, target_sr=target_sr)
        
        # Standardize duration (3 seconds = 66150 samples)
        target_len = int(3.0 * target_sr)
        if len(y) < target_len:
            y = np.pad(y, (0, target_len - len(y)), 'constant')
        else:
            y = y[:target_len]
            
        # Compute Mel-spectrogram
        n_fft = 2048
        hop_length = 512
        n_mels = 128
        
        window = np.hanning(n_fft)
        n_frames = 1 + int((len(y) - n_fft) / hop_length)
        stft_matrix = np.zeros((int(n_fft / 2 + 1), n_frames), dtype=complex)
        for t in range(n_frames):
            start = t * hop_length
            end = start + n_fft
            stft_matrix[:, t] = np.fft.rfft(y[start:end] * window)
            
        power_spec = np.abs(stft_matrix)**2
        
        # Apply filterbank
        fbank = get_mel_filterbank(target_sr, n_fft, n_mels=n_mels, fmax=8000)
        mel_spec = np.dot(fbank, power_spec)
        
        # Convert to decibel scale
        mel_spec_db = 10 * np.log10(mel_spec + 1e-10)
        peak = np.max(mel_spec_db)
        mel_spec_db = np.clip(mel_spec_db, peak - 80.0, peak)
        
        # Normalize to [0.0, 1.0] range
        mel_spec_norm = (mel_spec_db - (peak - 80.0)) / 80.0
        mel_spec_norm = np.clip(mel_spec_norm, 0.0, 1.0)
        
        # Format as batch Tensor: shape [1, 1, 128, time_steps] and pass forward
        try:
            input_tensor = torch.tensor(mel_spec_norm, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
            with torch.no_grad():
                outputs = cnn_model(input_tensor)
        except Exception as device_err:
            # Fallback to CPU if device execution fails (common for MPS bugs)
            print(f"[Warning] CNN inference failed on device {device}: {device_err}. Falling back to CPU.")
            input_tensor = torch.tensor(mel_spec_norm, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to("cpu")
            cnn_model_cpu = cnn_model.to("cpu")
            with torch.no_grad():
                outputs = cnn_model_cpu(input_tensor)
                
        # Forward pass & softmax probabilities
        probabilities = F.softmax(outputs, dim=1)[0].cpu().numpy()
        predicted_idx = np.argmax(probabilities)
            
        prediction = EMOTIONS[predicted_idx]
        prob_dict = {EMOTIONS[i]: float(probabilities[i]) for i in range(len(EMOTIONS))}
        return prob_dict, prediction
        
    except Exception as e:
        return {f"Error: {str(e)}": 1.0}, "Error during inference"


# =============================================================================
# 3. INTERACTIVE GRADIO DASHBOARD
# =============================================================================
def run_dual_inference(audio):
    if audio is None:
        return None, "", None, ""
        
    # In Gradio 5/6, Audio component returns a dictionary when type="filepath"
    if isinstance(audio, dict):
        audio_path = audio.get("path")
    else:
        audio_path = audio
        
    if not audio_path:
        return {"No Audio File": 1.0}, "No Audio File Detected", {"No Audio File": 1.0}, "No Audio File Detected"
        
    prob_classic, pred_classic = predict_classic(audio_path)
    prob_cnn, pred_cnn = predict_cnn(audio_path)
    
    return prob_classic, pred_classic, prob_cnn, pred_cnn

# Construct the UI Blocks
with gr.Blocks(theme=gr.themes.Soft(primary_hue="indigo", secondary_hue="slate")) as demo:
    gr.Markdown(
        """
        # 🎙️ Speech Sentiment Analysis Dashboard
        ### A modular framework to analyze and compare emotion classification directly from raw audio.
        """
    )
    
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### Input Audio Source")
            audio_input = gr.Audio(
                type="filepath", 
                label="Record from Microphone or Upload a WAV File",
                sources=["microphone", "upload"]
            )
            submit_btn = gr.Button("Analyze Audio", variant="primary")
            
    with gr.Row():
        # --- Classical ML Column ---
        with gr.Column(scale=1):
            gr.Markdown(f"### Model A: {classic_name} (Classical ML)")
            classic_output_label = gr.Textbox(label="Predicted Emotion", interactive=False)
            classic_output_chart = gr.Label(label="Emotion Class Probabilities", num_top_classes=5)
            
        # --- PyTorch CNN Column ---
        with gr.Column(scale=1):
            gr.Markdown("### Model B: ResNet-18 (Deep Learning CNN)")
            cnn_output_label = gr.Textbox(label="Predicted Emotion", interactive=False)
            cnn_output_chart = gr.Label(label="Emotion Class Probabilities", num_top_classes=5)

    # Bind input and output fields to the modular inference function
    submit_btn.click(
        fn=run_dual_inference,
        inputs=audio_input,
        outputs=[
            classic_output_chart, classic_output_label, 
            cnn_output_chart, cnn_output_label
        ]
    )

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", share=False)
