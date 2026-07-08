import os
import numpy as np
import soundfile as sf

# Define target emotions
EMOTIONS = ['Afraid', 'Angry', 'Euphoric', 'Happy', 'Joyful', 'Neutral', 'Sad', 'Surprised']

def hz_to_mel(hz):
    return 2595 * np.log10(1 + hz / 700.0)

def mel_to_hz(mel):
    return 700 * (10**(mel / 2595.0) - 1)

def get_mel_filterbank(sr, n_fft, n_mels=40, fmin=0.0, fmax=None):
    """Constructs a Mel filterbank matrix."""
    if fmax is None:
        fmax = sr / 2.0
    
    mel_min = hz_to_mel(fmin)
    mel_max = hz_to_mel(fmax)
    mels = np.linspace(mel_min, mel_max, n_mels + 2)
    hzs = mel_to_hz(mels)
    
    # Map frequency to FFT bins
    bins = np.floor((n_fft + 1) * hzs / sr).astype(int)
    
    fbank = np.zeros((n_mels, int(n_fft / 2 + 1)))
    for m in range(1, n_mels + 1):
        # Left slope
        if bins[m] > bins[m - 1]:
            for k in range(bins[m - 1], bins[m]):
                fbank[m - 1, k] = (k - bins[m - 1]) / (bins[m] - bins[m - 1])
        # Right slope
        if bins[m + 1] > bins[m]:
            for k in range(bins[m], bins[m + 1]):
                fbank[m - 1, k] = (bins[m + 1] - k) / (bins[m + 1] - bins[m])
                
    return fbank

def resample_linear(y, orig_sr, target_sr):
    """Resamples a 1D audio signal using linear interpolation in NumPy."""
    if orig_sr == target_sr:
        return y
    duration = len(y) / orig_sr
    num_samples = int(duration * target_sr)
    xp = np.arange(len(y))
    x = np.linspace(0, len(y) - 1, num_samples)
    return np.interp(x, xp, y)

def dct_type2(x, n_coef=20):
    """
    Computes 1D Discrete Cosine Transform (DCT-II) along the rows (axis 0)
    with orthogonal normalization.
    """
    N = x.shape[0]
    n = np.arange(N)
    k = np.arange(n_coef)[:, np.newaxis]
    dct_matrix = np.cos(np.pi / N * (n + 0.5) * k)
    
    # Apply orthonormalization scaling
    dct_matrix[0, :] *= np.sqrt(1.0 / N)
    dct_matrix[1:, :] *= np.sqrt(2.0 / N)
    
    return np.dot(dct_matrix, x)

def compute_mfcc(y, sr, n_mfcc=20):
    """Computes Mel-Frequency Cepstral Coefficients (MFCCs)."""
    n_fft = 2048
    hop_length = 512
    
    # 1. Framing and Windowing
    window = np.hanning(n_fft)
    n_frames = 1 + int((len(y) - n_fft) / hop_length)
    if n_frames <= 0:
        return np.zeros((n_mfcc, 1))
        
    stft_matrix = np.zeros((int(n_fft / 2 + 1), n_frames), dtype=complex)
    for t in range(n_frames):
        start = t * hop_length
        end = start + n_fft
        frame = y[start:end]
        if len(frame) < n_fft:
            frame = np.pad(frame, (0, n_fft - len(frame)), 'constant')
        stft_matrix[:, t] = np.fft.rfft(frame * window)
        
    power_spectrogram = np.abs(stft_matrix)**2
    
    # 2. Apply Mel Filterbank
    fbank = get_mel_filterbank(sr, n_fft, n_mels=40, fmax=8000)
    mel_spec = np.dot(fbank, power_spectrogram)
    
    # 3. Log scale
    log_mel_spec = np.log(mel_spec + 1e-10)
    
    # 4. Discrete Cosine Transform (DCT)
    return dct_type2(log_mel_spec, n_coef=n_mfcc)

def load_audio(file_path, target_sr=22050):
    """
    Robust audio loader that tries soundfile first, and falls back to audioread
    for browser formats (WebM, AAC, MP3, etc.). Resamples to target_sr using linear interpolation.
    """
    try:
        y, sr = sf.read(file_path)
        if len(y.shape) > 1:
            y = np.mean(y, axis=1)
    except Exception as sf_err:
        try:
            import audioread
            with audioread.audio_open(file_path) as f:
                sr = f.samplerate
                channels = f.channels
                data = []
                for buf in f:
                    data.append(buf)
                raw_data = b"".join(data)
                y = np.frombuffer(raw_data, dtype=np.int16).astype(np.float32) / 32768.0
                if channels > 1:
                    y = y.reshape(-1, channels)
                    y = np.mean(y, axis=1)
        except Exception as ar_err:
            raise RuntimeError(f"Failed loading audio with soundfile ({sf_err}) and audioread ({ar_err})")

    # Resample using pure NumPy linear interpolation
    y = resample_linear(y, sr, target_sr)
    return y, target_sr

def extract_features(file_path):
    """
    Extracts 20 MFCCs (means & standard deviations) from an audio file.
    Total feature length: 40
    """
    try:
        # Load audio using robust loader
        y, sr = load_audio(file_path, target_sr=22050)
            
        # Compute MFCCs
        mfccs = compute_mfcc(y, sr, n_mfcc=20)
        
        # Aggregate features across time (mean and std)
        mfccs_mean = np.mean(mfccs, axis=1)
        mfccs_std = np.std(mfccs, axis=1)
        
        return np.concatenate([mfccs_mean, mfccs_std])
        
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None

def get_dataset_files(audio_dir):
    dataset = []
    for emotion in EMOTIONS:
        emotion_dir = os.path.join(audio_dir, emotion)
        if not os.path.exists(emotion_dir):
            print(f"Warning: Directory not found: {emotion_dir}")
            continue
            
        for file in os.listdir(emotion_dir):
            if file.endswith('.wav'):
                file_path = os.path.join(emotion_dir, file)
                dataset.append((file_path, emotion))
                
    return dataset
