import os
import torch
from torch.utils.data import Dataset
import numpy as np
import soundfile as sf
from src.features import get_mel_filterbank, resample_linear

# Define target emotions and their directories
EMOTIONS = ['Afraid', 'Angry', 'Euphoric', 'Happy', 'Joyful', 'Neutral', 'Sad', 'Surprised']
EMOTION_TO_IDX = {emotion: idx for idx, emotion in enumerate(EMOTIONS)}

class SpeechSpectrogramDataset(Dataset):
    """
    Custom PyTorch Dataset for Speech Emotion Recognition.
    Converts raw WAV audio into 2D Mel-Spectrograms using soundfile and numpy.
    """
    def __init__(self, file_label_pairs, duration=3.0, sr=22050, n_mels=128, augment=False):
        self.file_label_pairs = file_label_pairs
        self.duration = duration
        self.sr = sr
        self.n_mels = n_mels
        self.augment = augment
        self.target_length = int(duration * sr)

    def __len__(self):
        return len(self.file_label_pairs)

    def __getitem__(self, idx):
        file_path, emotion = self.file_label_pairs[idx]
        label = EMOTION_TO_IDX[emotion]

        try:
            # 1. Load raw audio using soundfile
            y, native_sr = sf.read(file_path)
            
            # Convert stereo to mono
            if len(y.shape) > 1:
                y = np.mean(y, axis=1)
                
            # Resample if sample rate doesn't match target
            if native_sr != self.sr:
                y = resample_linear(y, native_sr, self.sr)

            # Apply raw audio augmentations during training
            if self.augment:
                # Add white noise
                if np.random.rand() < 0.4:
                    noise = np.random.randn(len(y)) * np.random.uniform(0.001, 0.005)
                    y = y + noise
                
                # Random time shift
                if np.random.rand() < 0.4:
                    shift = int(np.random.uniform(-0.2, 0.2) * self.sr)
                    y = np.roll(y, shift)

            # 2. Pad or truncate to target duration
            if len(y) < self.target_length:
                pad_len = self.target_length - len(y)
                y = np.pad(y, (0, pad_len), 'constant')
            else:
                y = y[:self.target_length]

            # 3. Compute Mel Spectrogram
            n_fft = 2048
            hop_length = 512
            
            # STFT
            window = np.hanning(n_fft)
            n_frames = 1 + int((len(y) - n_fft) / hop_length)
            stft_matrix = np.zeros((int(n_fft / 2 + 1), n_frames), dtype=complex)
            for t in range(n_frames):
                start = t * hop_length
                end = start + n_fft
                stft_matrix[:, t] = np.fft.rfft(y[start:end] * window)
                
            power_spec = np.abs(stft_matrix)**2
            
            # Apply filterbank
            fbank = get_mel_filterbank(self.sr, n_fft, n_mels=self.n_mels, fmax=8000)
            mel_spec = np.dot(fbank, power_spec)
            
            # Convert to log decibel scale
            mel_spec_db = 10 * np.log10(mel_spec + 1e-10)
            # Clip decibels relative to peak
            peak = np.max(mel_spec_db)
            mel_spec_db = np.clip(mel_spec_db, peak - 80.0, peak)

            # Normalize values to standard range [0, 1]
            mel_spec_norm = (mel_spec_db - (peak - 80.0)) / 80.0
            mel_spec_norm = np.clip(mel_spec_norm, 0.0, 1.0)

            # Convert to torch Tensor of shape [1, H, W]
            spec_tensor = torch.tensor(mel_spec_norm, dtype=torch.float32).unsqueeze(0)

            # Apply SpecAugment (frequency and time masking) during training
            if self.augment:
                spec_tensor = self._apply_spec_augment(spec_tensor)

            return spec_tensor, label
            
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            dummy_spec = torch.zeros((1, self.n_mels, 1 + int(self.target_length / 512)), dtype=torch.float32)
            return dummy_spec, label

    def _apply_spec_augment(self, spec, num_mask=1, freq_mask_pct=0.15, time_mask_pct=0.15):
        cloned = spec.clone()
        _, n_mels, n_frames = cloned.shape

        # 1. Frequency masking
        for _ in range(num_mask):
            mask_width = int(np.random.uniform(0.0, freq_mask_pct) * n_mels)
            if mask_width > 0:
                mask_start = np.random.randint(0, n_mels - mask_width)
                cloned[:, mask_start:mask_start+mask_width, :] = 0.0

        # 2. Time masking
        for _ in range(num_mask):
            mask_width = int(np.random.uniform(0.0, time_mask_pct) * n_frames)
            if mask_width > 0:
                mask_start = np.random.randint(0, n_frames - mask_width)
                cloned[:, :, mask_start:mask_start+mask_width] = 0.0

        return cloned
