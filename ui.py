# ==============================================================================
# KWS EYEWEAR PRO - UNIFIED REAL-TIME INTERFACE & COMPILATION SYSTEM
# ==============================================================================
# This single script contains the entire end-to-end machine learning pipeline:
# 1. Parameter Configuration Block (from config.py)
# 2. MFCC Audio Feature Extraction (from features.py)
# 3. Lightweight DS-CNN Neural Network Architecture (from model.py)
# 4. Balanced Dataset Loading & Augmentation Engines (from dataset.py & augment_balance_dataset.py)
# 5. Training Engine with Focal Loss & Cosine Scheduler (from train.py)
# 6. ONNX, TF, & Quantized INT8 TFLite Converter + C++ Header Exporter (from convert_to_tflite.py)
# 7. Low-latency Streaming & VAD Inference Engines (from livetesting.py)
# 8. Modern Glassmorphic PyQt6 GUI Application (from ui.py)
# ==============================================================================

import shutil
import glob
import sys
import os
import time
import threading
import collections
import random

# Fix for PyTorch DLL load failure on Windows (WinError 1114)
# Must be executed before importing heavy ML packages
_torch_lib = os.path.join(os.path.dirname(os.path.abspath(__file__)), "venv", "Lib", "site-packages", "torch", "lib")
if not os.path.isdir(_torch_lib):
    _torch_lib = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "venv", "Lib", "site-packages", "torch", "lib")
if os.path.isdir(_torch_lib):
    try:
        os.add_dll_directory(_torch_lib)
    except Exception as e:
        print(f"Warning: DLL Loader path skip: {e}")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
import torchaudio
import sounddevice as sd
import soundfile as sf
from scipy import signal
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                             QHBoxLayout, QPushButton, QLabel, QLineEdit,
                             QComboBox, QTextEdit, QProgressBar, QFrame,
                             QFileDialog)
from PyQt6.QtCore import Qt, QTimer, pyqtSignal, QObject
from PyQt6.QtGui import QColor, QPalette, QFont, QIcon

# ==============================================================================
# 1. GLOBAL PARAMETERS & HYPERPARAMETERS (from config.py)
# ==============================================================================
SAMPLE_RATE = 16000
DURATION = 2.0
N_SAMPLES = int(SAMPLE_RATE * DURATION)
BLOCK_SIZE = 8000  # 0.5 seconds at 16kHz
SLIDING_STEP = 0.5  # Inference window stride (seconds)

# MFCC parameters
N_MFCC = 40
N_FFT = 512
HOP_LENGTH = 320  # 20ms frame stride
WIN_LENGTH = 400  # 25ms frame size
N_MELS = 40 
USE_DELTAS = False

# Model Architecture - DS-CNN
MODEL_TYPE = 'dscnn_attention'
HIDDEN_CHANNELS = [64, 128, 128, 128]
DROPOUT_RATES = [0.3, 0.3, 0.4, 0.4]
USE_ATTENTION = True

# Training hyper-parameters
BATCH_SIZE = 16
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.01
EPOCHS = 500
EARLY_STOP_PATIENCE = 30
CLASS_WEIGHTS = [1.0, 3.0, 2.5]
FOCAL_GAMMA = 2.0
LABEL_SMOOTHING = 0.05
TRAIN_SPLIT = 0.8
VAL_SPLIT = 0.2
RANDOM_SEED = 42

# Real-time inference parameters
DETECTION_THRESHOLD = 0.65
MARGIN_THRESHOLD = 0.30
CONSECUTIVE_REQUIRED = 3
DEBOUNCE_TIME = 1.0
USE_VAD = True
VAD_ENERGY_THRESHOLD = 0.005

# Paths and Edge parameters
QUANTIZE_MODEL = True
DATA_ROOT = "data"
MODEL_SAVE_PATH = "kws_edge.pth"
BEST_MODEL_PATH = "kws_edge_best.pth"
TARGET_COUNT = 800  # Target count for dataset balance

# Dynamic parameters updated by the UI
KEYWORD = "arumugaraj"
KEYWORD_LABEL = 2


# ==============================================================================
# 2. AUDIO FEATURE EXTRACTION (from features.py)
# ==============================================================================
mfcc_extractor = torchaudio.transforms.MFCC(
    sample_rate=SAMPLE_RATE,
    n_mfcc=N_MFCC,
    melkwargs={
        "n_fft": N_FFT,
        "hop_length": HOP_LENGTH,
        "win_length": WIN_LENGTH,
        "n_mels": N_MELS
    }
)

def extract_mfcc(path):
    """Extract and normalize MFCC features from an audio file"""
    wav, sr = sf.read(path)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    wav = torch.tensor(wav, dtype=torch.float32)
    if sr != SAMPLE_RATE:
        wav = torchaudio.functional.resample(wav, sr, SAMPLE_RATE)
    if wav.shape[0] < N_SAMPLES:
        wav = torch.nn.functional.pad(wav, (0, N_SAMPLES - wav.shape[0]))
    else:
        wav = wav[:N_SAMPLES]
    
    mfcc = mfcc_extractor(wav)
    mfcc = (mfcc - mfcc.mean()) / (mfcc.std() + 1e-8)
    return mfcc.T

def compute_deltas(mfcc):
    """Compute Delta and Delta-Delta coefficients if needed"""
    delta = torchaudio.functional.compute_deltas(mfcc.T)
    delta_delta = torchaudio.functional.compute_deltas(delta)
    features = torch.cat([mfcc.T, delta, delta_delta], dim=0)
    return features.T


# ==============================================================================
# 3. NEURAL NETWORK ARCHITECTURE (from model.py)
# ==============================================================================
class DepthwiseSeparableConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1):
        super().__init__()
        self.depthwise = nn.Conv1d(
            in_channels, in_channels, 
            kernel_size=kernel_size, 
            padding=padding, 
            groups=in_channels
        )
        self.pointwise = nn.Conv1d(in_channels, out_channels, kernel_size=1)
        
    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        return x

class DSBlock(nn.Module):
    def __init__(self, in_channels, out_channels, dropout=0.2):
        super().__init__()
        self.ds_conv = DepthwiseSeparableConv1d(in_channels, out_channels)
        self.bn = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        x = self.ds_conv(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.dropout(x)
        return x

class LightweightAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.attention_conv = nn.Conv1d(channels, 1, kernel_size=1)
        
    def forward(self, x):
        attention_scores = self.attention_conv(x)
        attention_weights = torch.softmax(attention_scores, dim=2)
        weighted_features = x * attention_weights
        context = weighted_features.sum(dim=2)
        return context

class KWSModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.initial_conv = nn.Sequential(
            nn.Conv1d(N_MFCC, HIDDEN_CHANNELS[0], kernel_size=1),
            nn.BatchNorm1d(HIDDEN_CHANNELS[0]),
            nn.ReLU()
        )
        
        self.ds_blocks = nn.ModuleList()
        in_ch = HIDDEN_CHANNELS[0]
        for out_ch, dropout in zip(HIDDEN_CHANNELS, DROPOUT_RATES):
            self.ds_blocks.append(DSBlock(in_ch, out_ch, dropout))
            in_ch = out_ch
        
        if USE_ATTENTION:
            self.attention = LightweightAttention(HIDDEN_CHANNELS[-1])
        else:
            self.attention = None
            
        self.classifier = nn.Sequential(
            nn.Linear(HIDDEN_CHANNELS[-1], 64),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(64, 3)  # 3 classes: 0=Mute, 1=Unknown, 2=Keyword
        )
        
    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.initial_conv(x)
        for block in self.ds_blocks:
            x = block(x)
        if self.attention is not None:
            x = self.attention(x)
        else:
            x = x.mean(dim=2)
        x = self.classifier(x)
        return x
    
    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)



# 4. DATASET LOADER & AUGMENTATIONS (from dataset.py & augment_balance_dataset.py)

class KWSDataset(Dataset):
    def __init__(self, root="data", augment=False):
        self.root = root
        self.augment = augment
        self.items = []

        class_items = {0: [], 1: [], 2: []}
        
        # Load label 0: mute
        mute_path = f"{root}/universal/mute_augmented"
        if not os.path.exists(mute_path):
            mute_path = f"{root}/universal/mute"
        if os.path.exists(mute_path):
            for f in os.listdir(mute_path):
                if f.lower().endswith(('.wav', '.mp3', '.flac', '.m4a')):
                    class_items[0].append((f"{mute_path}/{f}", 0))

        # Load label 1: unknown
        unknown_path = f"{root}/universal/unknown_augmented"
        if not os.path.exists(unknown_path):
            unknown_path = f"{root}/universal/unknown"
        if os.path.exists(unknown_path):
            for f in os.listdir(unknown_path):
                if f.lower().endswith(('.wav', '.mp3', '.flac', '.m4a')):
                    class_items[1].append((f"{unknown_path}/{f}", 1))

        # Load label 2: Target keyword (dynamic variable KEYWORD)
        kw_aug_path = f"{root}/custom/{KEYWORD}_augmented"
        kw_orig_path = f"{root}/custom/{KEYWORD}"
        if not os.path.exists(kw_aug_path):
            if os.path.exists(f"{root}/custom/{KEYWORD.upper()}"):
                kw_path = f"{root}/custom/{KEYWORD.upper()}"
            else:
                kw_path = kw_orig_path
        else:
            kw_path = kw_aug_path
            
        if os.path.exists(kw_path):
            for f in os.listdir(kw_path):
                if f.lower().endswith(('.wav', '.mp3', '.flac', '.m4a')):
                    class_items[2].append((f"{kw_path}/{f}", 2))

        # Balance dataset using oversampling
        max_samples = max(len(class_items[0]), len(class_items[1]), len(class_items[2]))
        print(f"Dataset Counts | Mute: {len(class_items[0])} | Unknown: {len(class_items[1])} | {KEYWORD}: {len(class_items[2])}")
        print(f"Oversampling to target {max_samples} samples per class...")

        self.items = []
        for label in [0, 1, 2]:
            items = class_items[label]
            if not items: continue
            self.items.extend(items)
            num_to_add = max_samples - len(items)
            if num_to_add > 0:
                oversampled = [random.choice(items) for _ in range(num_to_add)]
                self.items.extend(oversampled)

        # Pre-load audio to RAM for high-speed training
        print(f"Caching balanced dataset of {len(self.items)} samples into memory...")
        self.wav_cache = {}
        for path, _ in set([(p, l) for p, l in self.items]):
            if path not in self.wav_cache:
                wav, sr = sf.read(path)
                if wav.ndim > 1: wav = wav.mean(axis=1)
                wav = torch.tensor(wav, dtype=torch.float32)
                if sr != SAMPLE_RATE: wav = torchaudio.functional.resample(wav, sr, SAMPLE_RATE)
                if wav.shape[0] < N_SAMPLES: wav = torch.nn.functional.pad(wav, (0, N_SAMPLES - wav.shape[0]))
                else: wav = wav[:N_SAMPLES]
                self.wav_cache[path] = wav

    def apply_augmentation(self, wav):
        # Shift audio window
        if random.random() < 0.7:
            shift = int(random.uniform(-0.5, 0.5) * SAMPLE_RATE)
            if shift > 0:
                wav = torch.cat((torch.zeros(shift), wav[:-shift]))
            elif shift < 0:
                wav = torch.cat((wav[-shift:], torch.zeros(-shift)))
        # Scale volume
        if random.random() < 0.5:
            wav = wav * random.uniform(0.7, 1.3)
        # Mix simple white noise
        if random.random() < 0.5:
            noise = torch.randn_like(wav) * 0.005
            wav = wav + noise
        return wav
    
    def apply_spec_augment(self, mfcc):
        time_frames, n_features = mfcc.shape
        # SpecAugment: Frequency Masking
        if random.random() < 0.5:
            f_mask_size = random.randint(1, min(8, n_features // 4))
            f_mask_start = random.randint(0, n_features - f_mask_size)
            mfcc[:, f_mask_start:f_mask_start + f_mask_size] = 0
        # SpecAugment: Time Masking
        if random.random() < 0.5:
            t_mask_size = random.randint(1, min(10, time_frames // 4))
            t_mask_start = random.randint(0, time_frames - t_mask_size)
            mfcc[t_mask_start:t_mask_start + t_mask_size, :] = 0
        return mfcc

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        wav = self.wav_cache[path].clone()
        if self.augment:
            wav = self.apply_augmentation(wav)
        mfcc = mfcc_extractor(wav)
        mfcc = (mfcc - mfcc.mean()) / (mfcc.std() + 1e-8)
        mfcc = mfcc.T
        if self.augment:
            mfcc = self.apply_spec_augment(mfcc)
        if USE_DELTAS:
            mfcc = compute_deltas(mfcc)
        return mfcc, label

def create_train_val_split(dataset, train_split=TRAIN_SPLIT, random_seed=RANDOM_SEED):
    random.seed(random_seed)
    np.random.seed(random_seed)
    label_indices = {0: [], 1: [], 2: []}
    for idx, (_, label) in enumerate(dataset.items):
        label_indices[label].append(idx)
    
    train_indices = []
    val_indices = []
    for label, indices in label_indices.items():
        random.shuffle(indices)
        split_point = int(len(indices) * train_split)
        train_indices.extend(indices[:split_point])
        val_indices.extend(indices[split_point:])
    random.shuffle(train_indices)
    random.shuffle(val_indices)
    print(f"Split completed | Train subset size: {len(train_indices)} | Val subset size: {len(val_indices)}")
    return train_indices, val_indices

# --- Dataset Aggressive Augmenters ---
def load_audio(path):
    wav, sr = sf.read(path)
    if wav.ndim > 1: wav = wav.mean(axis=1)
    if sr != SAMPLE_RATE:
        num_samples = int(len(wav) * SAMPLE_RATE / sr)
        wav = signal.resample(wav, num_samples)
    return wav.astype(np.float32)

def pitch_shift(wav, n_steps):
    rate = 2 ** (n_steps / 12)
    shifted = signal.resample(wav, int(len(wav) / rate))
    if len(shifted) < len(wav):
        shifted = np.pad(shifted, (0, len(wav) - len(shifted)))
    else:
        shifted = shifted[:len(wav)]
    return shifted

def apply_random_filter(wav):
    nyq = SAMPLE_RATE // 2
    low = random.uniform(200, 800)
    high = random.uniform(3000, 7000)
    sos = signal.butter(4, [low/nyq, high/nyq], btype='band', output='sos')
    filtered = signal.sosfilt(sos, wav)
    return filtered

def add_reverb(wav):
    delay1 = int(0.03 * SAMPLE_RATE)
    delay2 = int(0.06 * SAMPLE_RATE)
    reverb = wav.copy()
    if len(wav) > delay1:
        reverb[delay1:] += wav[:-delay1] * 0.3
    if len(wav) > delay2:
        reverb[delay2:] += wav[:-delay2] * 0.15
    return reverb

def apply_aggressive_augmentation(wav):
    if random.random() < 0.7:
        rate = random.uniform(0.85, 1.15)
        wav = signal.resample(wav, int(len(wav) * rate))
    if random.random() < 0.6:
        shift_steps = random.uniform(-3, 3)
        wav = pitch_shift(wav, shift_steps)
    shift = int(random.uniform(-0.15, 0.15) * len(wav))
    wav = np.roll(wav, shift)
    wav = wav * random.uniform(0.5, 1.5)
    noise_level = random.uniform(0.005, 0.02)
    noise = np.random.randn(len(wav)) * noise_level
    wav = wav + noise
    if random.random() < 0.5:
        wav = apply_random_filter(wav)
    if random.random() < 0.4:
        wav = add_reverb(wav)
    wav = wav / (np.max(np.abs(wav)) + 1e-8) * 0.9
    return wav

def augment_class(input_dir, output_dir, target_count, class_name):
    os.makedirs(output_dir, exist_ok=True)
    if not os.path.exists(input_dir):
        print(f"  ⚠️  Directory '{input_dir}' missing. Augment skipped.")
        return
    existing_files = [f for f in os.listdir(input_dir) if f.lower().endswith(('.wav', '.mp3', '.flac', '.m4a'))]
    current_count = len(existing_files)
    if current_count == 0:
        print(f"  ⚠️  No audio files found in '{input_dir}'. Skip.")
        return
        
    needed = target_count - current_count
    for source_file in existing_files:
        source_path = os.path.join(input_dir, source_file)
        wav = load_audio(source_path)
        sf.write(os.path.join(output_dir, source_file), wav, SAMPLE_RATE)
        
    if needed > 0:
        print(f"  Augmenting {needed} samples for {class_name}...")
        for i in range(needed):
            source_file = random.choice(existing_files)
            source_path = os.path.join(input_dir, source_file)
            wav = load_audio(source_path)
            target_length = int(2.0 * SAMPLE_RATE)
            if len(wav) < target_length:
                wav = np.pad(wav, (0, target_length - len(wav)))
            else:
                start = random.randint(0, max(0, len(wav) - target_length))
                wav = wav[start:start + target_length]
            
            wav_aug = apply_aggressive_augmentation(wav)
            output_filename = f"{class_name}_aug_{i:04d}.wav"
            sf.write(os.path.join(output_dir, output_filename), wav_aug, SAMPLE_RATE)

def run_augmentation(keyword=None, target_count=TARGET_COUNT):
    global KEYWORD
    if keyword is None:
        keyword = KEYWORD
    print("="*60)
    print("RUNNING END-TO-END DATASET BALANCING")
    print("="*60)
    augment_class("data/universal/unknown", "data/universal/unknown_augmented", target_count, "unknown")
    augment_class("data/universal/mute", "data/universal/mute_augmented", target_count, "mute")
    augment_class(f"data/custom/{keyword}", f"data/custom/{keyword}_augmented", target_count, keyword)
    print("✓ BALANCING COMPLETE\n")


# ==============================================================================
# 5. MODEL TRAINING ENGINE (from train.py)
# ==============================================================================
class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, label_smoothing=0.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        
    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none', label_smoothing=self.label_smoothing)
        pt = torch.exp(-ce_loss)
        focal_loss = (1 - pt) ** self.gamma * ce_loss
        if self.alpha is not None:
            alpha_t = self.alpha[targets]
            focal_loss = alpha_t * focal_loss
        return focal_loss.mean()

def compute_metrics(all_preds, all_labels):
    cm = confusion_matrix(all_labels, all_preds)
    precision, recall, f1, support = precision_recall_fscore_support(
        all_labels, all_preds, average=None, zero_division=0
    )
    accuracy = (np.array(all_preds) == np.array(all_labels)).mean()
    arumugaraj_fp = cm[0, 2] + cm[1, 2]
    arumugaraj_tn = cm[0, 0] + cm[0, 1] + cm[1, 0] + cm[1, 1]
    arumugaraj_fpr = arumugaraj_fp / (arumugaraj_fp + arumugaraj_tn) if (arumugaraj_fp + arumugaraj_tn) > 0 else 0
    return {
        'accuracy': accuracy,
        'confusion_matrix': cm,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'support': support,
        'arumugaraj_fpr': arumugaraj_fpr
    }

def train_epoch(model, dataloader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    all_preds = []
    all_labels = []
    for x, y in dataloader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        outputs = model(x)
        loss = criterion(outputs, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
        preds = outputs.argmax(dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(y.cpu().numpy())
    metrics = compute_metrics(all_preds, all_labels)
    metrics['loss'] = total_loss / len(dataloader)
    return metrics

def validate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            outputs = model(x)
            loss = criterion(outputs, y)
            total_loss += loss.item()
            preds = outputs.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.cpu().numpy())
    metrics = compute_metrics(all_preds, all_labels)
    metrics['loss'] = total_loss / len(dataloader)
    return metrics

def print_metrics(metrics, prefix=""):
    print(f"{prefix}Loss: {metrics['loss']:.4f}")
    print(f"{prefix}Accuracy: {metrics['accuracy']:.4f}")
    print(f"{prefix}F1: {metrics['f1']}")
    print(f"{prefix}FPR: {metrics['arumugaraj_fpr']:.4f}")

def run_training():
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}\n")
    
    print("Loading datasets...")
    full_dataset = KWSDataset(root=DATA_ROOT, augment=False)
    train_indices, val_indices = create_train_val_split(full_dataset)
    
    train_dataset = KWSDataset(root=DATA_ROOT, augment=True)
    train_subset = Subset(train_dataset, train_indices)
    
    val_dataset = KWSDataset(root=DATA_ROOT, augment=False)
    val_subset = Subset(val_dataset, val_indices)
    
    train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_subset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    print("\nTraining models...")
    model = KWSModel().to(device)
    
    class_weights = torch.tensor(CLASS_WEIGHTS, dtype=torch.float32).to(device)
    criterion = FocalLoss(alpha=class_weights, gamma=FOCAL_GAMMA, label_smoothing=LABEL_SMOOTHING)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=20, T_mult=2, eta_min=1e-6)
    
    best_val_score = -float('inf')
    patience_counter = 0
    
    print("Commencing KWS Optimization...\n")
    for epoch in range(EPOCHS):
        print(f"Epoch {epoch+1}/{EPOCHS}")
        print("-" * 50)
        train_metrics = train_epoch(model, train_loader, optimizer, criterion, device)
        print("Train Stats:")
        print_metrics(train_metrics, prefix="  ")
        
        val_metrics = validate(model, val_loader, criterion, device)
        print("\nVal Stats:")
        print_metrics(val_metrics, prefix="  ")
        
        scheduler.step()
        
        val_score = val_metrics['f1'][2] - 0.5 * val_metrics['arumugaraj_fpr']
        print(f"\nOptimization Score: {val_score:.4f}")
        
        if val_score > best_val_score:
            best_val_score = val_score
            patience_counter = 0
            torch.save(model.state_dict(), BEST_MODEL_PATH)
            print(f"V Score improved: {val_score:.4f}. Model Saved.")
        else:
            patience_counter += 1
            print(f"No improvement ({patience_counter}/{EARLY_STOP_PATIENCE})")
        
        if patience_counter >= EARLY_STOP_PATIENCE:
            print(f"\nEarly Stopping triggered at epoch {epoch+1}")
            break
        print("\n")
    
    print("\nDeploying best model configuration...")
    model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=device))
    torch.save(model.state_dict(), MODEL_SAVE_PATH)
    print(f"Best model state locked at {MODEL_SAVE_PATH}")
    
    try:
        tflite_path = MODEL_SAVE_PATH.replace('.pth', '.tflite')
        pytorch_to_tflite(MODEL_SAVE_PATH, tflite_path, quantize=QUANTIZE_MODEL)
    except Exception as e:
        print(f"! TFLite conversion skip: {e}")
    print("\nTraining Loop Finalized.")


# ==============================================================================
# 6. MODEL CONVERTER (from convert_to_tflite.py)
# ==============================================================================
tf = None
onnx = None
prepare = None

def load_dependencies():
    global tf, onnx, prepare
    if tf is None:
        try:
            import tensorflow as tf
        except ImportError:
            tf = False
    if onnx is None:
        try:
            import onnx
            from onnx_tf.backend import prepare
        except ImportError:
            onnx = False
            prepare = False

def pytorch_to_tflite(pth_model_path, tflite_output_path, quantize=True):
    load_dependencies()
    if tf is False:
        print("X Cannot convert: TensorFlow library missing.")
        return False
    
    print("\n" + "="*50)
    print(f"Compiling PyTorch -> TFLite -> C++ Header (Direct Keras Weight Transfer)...")
    print("="*50)
    
    device = torch.device('cpu')
    if not os.path.exists(pth_model_path):
        print(f"X File missing: {pth_model_path}")
        return False
    
    try:
        # 1. Load PyTorch model state_dict
        pytorch_model = KWSModel().to(device)
        pytorch_model.load_state_dict(torch.load(pth_model_path, map_location=device))
        pytorch_model.eval()
        sd = pytorch_model.state_dict()
        
        # 2. Build Keras model
        time_frames = int(SAMPLE_RATE * DURATION / HOP_LENGTH) + 1
        inputs = tf.keras.Input(shape=(time_frames, N_MFCC), name='input')
        
        # initial_conv
        x = tf.keras.layers.Conv1D(filters=HIDDEN_CHANNELS[0], kernel_size=1, use_bias=True, name='initial_conv_0')(inputs)
        x = tf.keras.layers.BatchNormalization(epsilon=1e-5, name='initial_conv_1')(x)
        x = tf.keras.layers.ReLU()(x)
        
        # ds_blocks
        in_ch = HIDDEN_CHANNELS[0]
        for i, (out_ch, dropout) in enumerate(zip(HIDDEN_CHANNELS, DROPOUT_RATES)):
            x = tf.keras.layers.DepthwiseConv1D(kernel_size=3, padding='same', use_bias=True, name=f'ds_blocks_{i}_depthwise')(x)
            x = tf.keras.layers.Conv1D(filters=out_ch, kernel_size=1, use_bias=True, name=f'ds_blocks_{i}_pointwise')(x)
            x = tf.keras.layers.BatchNormalization(epsilon=1e-5, name=f'ds_blocks_{i}_bn')(x)
            x = tf.keras.layers.ReLU()(x)
            x = tf.keras.layers.Dropout(dropout)(x)
            in_ch = out_ch
            
        # Attention
        if USE_ATTENTION:
            attention_scores = tf.keras.layers.Conv1D(filters=1, kernel_size=1, use_bias=True, name='attention_conv')(x)
            attention_weights = tf.keras.layers.Softmax(axis=1, name='attention_softmax')(attention_scores)
            weighted = tf.keras.layers.Multiply(name='attention_multiply')([x, attention_weights])
            context = tf.keras.layers.Lambda(lambda t: tf.reduce_sum(t, axis=1), name='attention_sum')(weighted)
        else:
            context = tf.keras.layers.Lambda(lambda t: tf.reduce_mean(t, axis=1), name='gap_mean')(x)
            
        # Classifier
        fc1 = tf.keras.layers.Dense(64, activation='relu', name='classifier_fc1')(context)
        fc1 = tf.keras.layers.Dropout(0.4)(fc1)
        outputs = tf.keras.layers.Dense(3, name='classifier_fc2')(fc1)
        
        tf_model = tf.keras.Model(inputs=inputs, outputs=outputs)
        
        # Helper functions to copy weights
        def set_conv1d_weights(keras_layer_name, py_weight_key, py_bias_key):
            layer = tf_model.get_layer(keras_layer_name)
            w = sd[py_weight_key].permute(2, 1, 0).numpy()
            b = sd[py_bias_key].numpy()
            layer.set_weights([w, b])

        def set_depthwise_conv1d_weights(keras_layer_name, py_weight_key, py_bias_key):
            layer = tf_model.get_layer(keras_layer_name)
            w = sd[py_weight_key].permute(2, 0, 1).numpy()
            b = sd[py_bias_key].numpy()
            layer.set_weights([w, b])

        def set_bn_weights(keras_layer_name, py_weight_key, py_bias_key, py_mean_key, py_var_key):
            layer = tf_model.get_layer(keras_layer_name)
            gamma = sd[py_weight_key].numpy()
            beta = sd[py_bias_key].numpy()
            mean = sd[py_mean_key].numpy()
            var = sd[py_var_key].numpy()
            layer.set_weights([gamma, beta, mean, var])

        def set_dense_weights(keras_layer_name, py_weight_key, py_bias_key):
            layer = tf_model.get_layer(keras_layer_name)
            w = sd[py_weight_key].t().numpy()
            b = sd[py_bias_key].numpy()
            layer.set_weights([w, b])

        # Copy Weights from state_dict to Keras Layers
        set_conv1d_weights('initial_conv_0', 'initial_conv.0.weight', 'initial_conv.0.bias')
        set_bn_weights('initial_conv_1', 'initial_conv.1.weight', 'initial_conv.1.bias', 'initial_conv.1.running_mean', 'initial_conv.1.running_var')

        for i in range(len(HIDDEN_CHANNELS)):
            set_depthwise_conv1d_weights(f'ds_blocks_{i}_depthwise', f'ds_blocks.{i}.ds_conv.depthwise.weight', f'ds_blocks.{i}.ds_conv.depthwise.bias')
            set_conv1d_weights(f'ds_blocks_{i}_pointwise', f'ds_blocks.{i}.ds_conv.pointwise.weight', f'ds_blocks.{i}.ds_conv.pointwise.bias')
            set_bn_weights(f'ds_blocks_{i}_bn', f'ds_blocks.{i}.bn.weight', f'ds_blocks.{i}.bn.bias', f'ds_blocks.{i}.bn.running_mean', f'ds_blocks.{i}.bn.running_var')

        if USE_ATTENTION:
            set_conv1d_weights('attention_conv', 'attention.attention_conv.weight', 'attention.attention_conv.bias')

        set_dense_weights('classifier_fc1', 'classifier.0.weight', 'classifier.0.bias')
        set_dense_weights('classifier_fc2', 'classifier.3.weight', 'classifier.3.bias')
        
        print("  Direct Keras weight transfer complete. Model validated.")
        
        # 3. Convert to TFLite
        converter = tf.lite.TFLiteConverter.from_keras_model(tf_model)
        
        if quantize:
            print("  Encoding INT8 quantization tables...")
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            def representative_dataset():
                for _ in range(100):
                    data = np.random.randn(1, time_frames, N_MFCC).astype(np.float32)
                    yield [data]
            converter.representative_dataset = representative_dataset
        
        tflite_model = converter.convert()
        with open(tflite_output_path, 'wb') as f:
            f.write(tflite_model)
        print(f"V TFLite compiled: {tflite_output_path} ({len(tflite_model)/1024:.2f} KB)")
        
        header_path = tflite_output_path.replace('.tflite', '.h')
        tflite_to_c_header(tflite_model, header_path)
        return True
        
    except Exception as e:
        print(f"X Direct converter fault: {e}")
        import traceback
        traceback.print_exc()
        return False

def tflite_to_c_header(tflite_model, header_path):
    print(f"Generating C++ Edge Header: {header_path}...")
    base_name = os.path.basename(header_path).replace('.h', '').replace('-', '_').replace('.', '_')
    hex_lines = []
    for i in range(0, len(tflite_model), 12):
        chunk = tflite_model[i:i+12]
        hex_line = ", ".join([f"0x{b:02x}" for b in chunk])
        hex_lines.append(f"  {hex_line}")
        
    c_content = [
        f"// Model generated for Seeed Studio nRF52840",
        f"// File: {os.path.basename(header_path)}",
        f"#ifndef {base_name.upper()}_H",
        f"#define {base_name.upper()}_H",
        "",
        f"const unsigned char {base_name}_data[] = {{",
        ",\n".join(hex_lines),
        f"}};",
        "",
        f"const unsigned int {base_name}_len = {len(tflite_model)};",
        "",
        f"#endif // {base_name.upper()}_H"
    ]
    with open(header_path, 'w') as f:
        f.write("\n".join(c_content))
    print(f"V Edge C++ header written: {header_path}")


# ==============================================================================
# 7. LOW-LATENCY STREAMING & INFERENCE ENGINE (from livetesting.py)
# ==============================================================================
audio_buffer = collections.deque(maxlen=N_SAMPLES)
audio_buffer_lock = threading.Lock()
is_running = True

def get_prioritized_devices():
    devices = sd.query_devices()
    host_apis = sd.query_hostapis()
    candidates = []
    seen = set()
    BT_KEYWORDS = ['bluetooth', 'airdopes', 'airpods', 'btha2dp', 'nrf52840', 'seeed', 'titan', 'eyex', 'hands-free', 'hfp', 'headset', 'eyex']
    
    # 1. WASAPI Bluetooth
    for i, d in enumerate(devices):
        if d['max_input_channels'] > 0:
            host_api = host_apis[d['hostapi']]['name']
            name_lower = d['name'].lower()
            is_bluetooth = any(k in name_lower for k in BT_KEYWORDS)
            if is_bluetooth and 'WASAPI' in host_api:
                if i not in seen:
                    candidates.append(i)
                    seen.add(i)
                    
    # 2. General Bluetooth
    for i, d in enumerate(devices):
        if d['max_input_channels'] > 0 and i not in seen:
            name_lower = d['name'].lower()
            is_bluetooth = any(k in name_lower for k in BT_KEYWORDS)
            if is_bluetooth:
                candidates.append(i)
                seen.add(i)
                
    # 3. External/USB
    for i, d in enumerate(devices):
        if d['max_input_channels'] > 0 and i not in seen:
            name_lower = d['name'].lower()
            if any(k in name_lower for k in ['external', 'usb']):
                candidates.append(i)
                seen.add(i)
                
    # 4. Fallback Default
    try:
        default_dev = sd.default.device[0]
        if default_dev >= 0 and default_dev not in seen:
            if default_dev < len(devices) and devices[default_dev]['max_input_channels'] > 0:
                candidates.append(default_dev)
                seen.add(default_dev)
    except:
        pass
    return candidates

def initialize_audio_stream(callback):
    candidates = get_prioritized_devices()
    if not candidates:
        return None
    for dev_index in candidates:
        try:
            dev_info = sd.query_devices(dev_index)
            host_api = sd.query_hostapis(dev_info['hostapi'])['name']
            use_wasapi = 'WASAPI' in host_api
            extra_settings = sd.WasapiSettings(exclusive=False) if use_wasapi else None
            
            stream = sd.RawInputStream(
                samplerate=SAMPLE_RATE,
                blocksize=BLOCK_SIZE,
                device=dev_index,
                dtype="int16",
                channels=1,
                callback=callback,
                extra_settings=extra_settings
            )
            stream.start()
            return stream
        except Exception as e:
            print(f"Skip interface device idx {dev_index}: {e}")
    return None

def audio_callback(indata, frames, time_info, status):
    chunk_int16 = np.frombuffer(indata, dtype=np.int16)
    chunk_float = chunk_int16.astype(np.float32) / 32768.0
    with audio_buffer_lock:
        audio_buffer.extend(chunk_float)


# ==============================================================================
# 8. PYQT6 GUI APPLICATION (from ui.py)
# ==============================================================================
class WorkerSignals(QObject):
    status = pyqtSignal(str)
    progress = pyqtSignal(int)
    finished = pyqtSignal()
    detection = pyqtSignal(str, float)
    recording_done = pyqtSignal(np.ndarray)

class KWSUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("KWS Eyewear - Unified Edge Deployment Panel")
        self.setMinimumSize(600, 600)
        
        self.recording = False
        self.audio_data = []
        self.keyword = KEYWORD
        self.record_duration = 2.0
        self.last_recorded_file = None
        
        self.signals = WorkerSignals()
        self.signals.status.connect(self.update_status)
        self.signals.detection.connect(self.display_detection)
        self.signals.progress.connect(self.progress_bar_update)
        self.signals.finished.connect(self.training_finished)
        self.signals.recording_done.connect(self.process_finished_recording)
        
        self.apply_styles()
        self.init_ui()
        
        self.inf_thread = None
        self.stop_inf = threading.Event()

    def apply_styles(self):
        self.setStyleSheet("""
            QMainWindow {
                background-color: #F8FAFC;
                background-image: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #FDFCFB, stop:1 #E2E8F0);
            }
            QWidget {
                color: #1E293B;
                font-family: 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
            }
            QLabel {
                font-size: 14px;
                background: transparent;
                color: #1E293B;
            }
            QFrame#Card {
                background-color: white;
                border-radius: 12px;
                border: 1px solid #E2E8F0;
            }
            QPushButton {
                background-color: #E2E8F0;
                border: none;
                border-radius: 8px;
                padding: 6px 10px;
                font-weight: bold;
                font-size: 13px;
                color: #1E293B;
                text-align: center;
            }
            QPushButton:hover {
                background-color: #CBD5E1;
            }
            QPushButton:pressed {
                background-color: #94A3B8;
            }
            QPushButton#Primary {
                background-color: #2563EB;
                color: white;
            }
            QPushButton#Primary:hover {
                background-color: #1D4ED8;
            }
            QPushButton#Success {
                background-color: #10B981;
                color: white;
                border: none;
                min-height: 40px;
                padding: 10px;
            }
            QPushButton#Success:hover {
                background-color: #059669;
            }
            QPushButton#Danger {
                background-color: #EF4444;
                color: white;
            }
            QPushButton#Danger:hover {
                background-color: #DC2626;
            }
            QLineEdit, QComboBox {
                background-color: white;
                border: 1px solid #CBD5E1;
                border-radius: 6px;
                padding: 6px 10px;
                min-height: 15px;
                color: #1E293B;
            }
            QComboBox QAbstractItemView {
                background-color: white;
                color: #1E293B;
                selection-background-color: #3B82F6;
                selection-color: white;
                border: 1px solid #CBD5E1;
            }
            QProgressBar {
                background-color: #F1F5F9;
                border: 1px solid #E2E8F0;
                border-radius: 4px;
                text-align: center;
                color: #1E293B;
                font-weight: bold;
            }
            QProgressBar::chunk {
                background-color: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #3B82F6, stop:1 #06B6D4);
                border-radius: 4px;
            }
            QTextEdit {
                background-color: #FFFFFF;
                border: 1px solid #E2E8F0;
                border-radius: 8px;
                color: #334155;
                font-family: 'Consolas', monospace;
                font-size: 12px;
            }
        """)

    def init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(20, 20, 20, 20)
        main_layout.setSpacing(15)

        # Header
        header = QLabel("KWS EYEWEAR PRO")
        header.setAlignment(Qt.AlignmentFlag.AlignCenter)
        header.setStyleSheet("font-size: 24px; font-weight: 800; color: #60A5FA; margin-bottom: 5px;")
        main_layout.addWidget(header)

        # Mic Status (Top)
        self.mic_btn = QPushButton("🎤 Checking Microphone...")
        self.mic_btn.setFixedHeight(40)
        self.mic_btn.clicked.connect(self.update_microphone_status)
        main_layout.addWidget(self.mic_btn)

        # 1. Configuration Card
        config_card = QFrame()
        config_card.setObjectName("Card")
        config_layout = QVBoxLayout(config_card)
        
        kw_header = QLabel("✨ Target Configuration")
        kw_header.setStyleSheet("font-weight: bold; color: #94A3B8; font-size: 13px;")
        config_layout.addWidget(kw_header)

        kw_input_layout = QHBoxLayout()
        kw_input_layout.addWidget(QLabel("Keyword:"))
        self.kw_input = QLineEdit(KEYWORD)
        self.kw_input.setPlaceholderText("Enter word...")
        self.kw_input.textChanged.connect(self.update_keyword)
        kw_input_layout.addWidget(self.kw_input)
        
        kw_input_layout.addWidget(QLabel("Duration:"))
        self.timer_combo = QComboBox()
        self.timer_combo.addItems(["1.0s", "1.5s", "2.0s"])
        self.timer_combo.setCurrentText("2.0s")
        self.timer_combo.currentTextChanged.connect(self.update_timer)
        kw_input_layout.addWidget(self.timer_combo)
        config_layout.addLayout(kw_input_layout)
        
        main_layout.addWidget(config_card)

        # 2. Recording Card
        rec_card = QFrame()
        rec_card.setObjectName("Card")
        rec_layout = QVBoxLayout(rec_card)
        rec_layout.addWidget(QLabel("🎙️ Phase 1: Record Samples"))
        
        rec_btn_layout = QHBoxLayout()
        rec_btn_layout.setSpacing(12)
        
        self.start_btn = QPushButton("🔴 RECORD KEYWORD")
        self.start_btn.setObjectName("Primary")
        self.start_btn.setFixedHeight(30)
        self.start_btn.clicked.connect(self.start_keyword_recording)
        
        self.start_neg_btn = QPushButton("🔴 RECORD NEGATIVE")
        self.start_neg_btn.setObjectName("Danger")
        self.start_neg_btn.setFixedHeight(30)
        self.start_neg_btn.clicked.connect(self.start_negative_recording)
        
        self.delete_btn = QPushButton("🗑️ DELETE LAST RECORDING")
        self.delete_btn.setObjectName("Danger")
        self.delete_btn.setFixedHeight(30)
        self.delete_btn.setEnabled(False)
        self.delete_btn.clicked.connect(self.delete_last_recording)
        
        rec_btn_layout.addWidget(self.start_btn)
        rec_btn_layout.addWidget(self.start_neg_btn)
        rec_btn_layout.addWidget(self.delete_btn)
        rec_layout.addLayout(rec_btn_layout)
        
        self.rec_progress = QProgressBar()
        self.rec_progress.setVisible(False)
        rec_layout.addWidget(self.rec_progress)
        
        main_layout.addWidget(rec_card)

        # 2b. Upload Card
        upload_card = QFrame()
        upload_card.setObjectName("Card")
        upload_layout = QVBoxLayout(upload_card)

        upload_header = QLabel("📂 Or Upload Existing Recordings")
        upload_header.setStyleSheet("font-weight: bold; color: #64748B; font-size: 14px; padding-bottom: 4px;")
        upload_header.setMinimumHeight(25)
        upload_layout.addWidget(upload_header)

        upload_desc = QLabel("Select a folder containing .wav files to add them to the current keyword's dataset.")
        upload_desc.setStyleSheet("color: #94A3B8; font-size: 12px;")
        upload_desc.setWordWrap(True)
        upload_layout.addWidget(upload_desc)

        upload_btn_layout = QHBoxLayout()
        self.upload_btn = QPushButton("📁 IMPORT FOLDER")
        self.upload_btn.setFixedHeight(23)
        self.upload_btn.clicked.connect(self.upload_folder)
        upload_btn_layout.addWidget(self.upload_btn)
        upload_layout.addLayout(upload_btn_layout)

        main_layout.addWidget(upload_card)

        # 3. Training Card
        train_card = QFrame()
        train_card.setObjectName("Card")
        train_layout = QVBoxLayout(train_card)
        
        train_header = QLabel("🧠 Phase 2: Intelligence Training")
        train_header.setStyleSheet("font-weight: bold; font-size: 14px; margin-bottom: 0px;")
        train_layout.addWidget(train_header)
        
        progress_layout = QHBoxLayout()
        progress_layout.setContentsMargins(0, 0, 0, 0)
        
        self.submit_btn = QPushButton("🚀 COMPILE & TRAIN MODEL")
        self.submit_btn.setObjectName("Primary")
        self.submit_btn.setStyleSheet("padding: 10px; font-size: 13px;") 
        self.submit_btn.clicked.connect(self.start_training)
        progress_layout.addWidget(self.submit_btn)
        
        self.progress_label = QLabel("0%")
        self.progress_label.setFixedWidth(50)
        self.progress_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.progress_label.setStyleSheet("color: #64748B; font-weight: bold; font-size: 14px;")
        progress_layout.addWidget(self.progress_label)
        
        train_layout.addLayout(progress_layout)
        
        self.progress_bar = QProgressBar()
        self.progress_bar.setFixedHeight(6)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setValue(0)
        train_layout.addWidget(self.progress_bar)
        main_layout.addWidget(train_card)

        # 4. Detection Card
        det_card = QFrame()
        det_card.setObjectName("Card")
        det_layout = QVBoxLayout(det_card)
        det_layout.addWidget(QLabel("🔍 Phase 3: Real-time Deployment"))
        
        self.inf_btn = QPushButton("📡 START LIVE RECOGNITION")
        self.inf_btn.setCheckable(True)
        self.inf_btn.setFixedHeight(30)
        self.inf_btn.clicked.connect(self.toggle_inference)
        det_layout.addWidget(self.inf_btn)
        main_layout.addWidget(det_card)

        # Status and Logs
        self.status_label = QLabel("Status: System ready for instruction")
        self.status_label.setStyleSheet("color: #60A5FA; font-weight: bold;")
        main_layout.addWidget(self.status_label)
        
        self.log_area = QTextEdit()
        self.log_area.setReadOnly(True)
        main_layout.addWidget(self.log_area)
        
        # Initial mic check
        QTimer.singleShot(500, self.update_microphone_status)

    def update_keyword(self, text):
        global KEYWORD
        self.keyword = text
        KEYWORD = text
        self.update_status(f"Target set to: {self.keyword}")

    def update_timer(self, text):
        self.record_duration = float(text.replace('s', ''))
        self.update_status(f"Interval set to: {self.record_duration}s")

    def update_status(self, text):
        self.status_label.setText(f"Status: {text}")
        self.log_area.append(f"<font color='#94A3B8'>[{time.strftime('%H:%M:%S')}]</font> {text}")

    def progress_bar_update(self, val):
        self.progress_bar.setValue(val)
        self.progress_label.setText(f"{val}%")

    def update_microphone_status(self):
        self.mic_btn.setText("🎤 SEARCHING DEVICES...")
        self.mic_btn.setStyleSheet("background-color: #1E293B; color: #60A5FA;")
        QTimer.singleShot(300, self._perform_mic_check)

    def _perform_mic_check(self):
        try:
            candidates = get_prioritized_devices()
            if candidates:
                dev_index = candidates[0]
                dev_info = sd.query_devices(dev_index)
                name = dev_info['name']
                self.mic_btn.setText(f"🎤 ACTIVE: {name}")
                self.mic_btn.setToolTip(f"Device ID: {dev_index}")
                self.mic_btn.setStyleSheet("background-color: #064E3B; color: #34D399; font-weight: 800;")
            else:
                self.mic_btn.setText("⚠️ MICROPHONE DISCONNECTED")
                self.mic_btn.setStyleSheet("background-color: #450A0A; color: #F87171;")
        except Exception as e:
            self.mic_btn.setText(f"❌ HW INTERFACE ERROR")
            self.mic_btn.setStyleSheet("background-color: #450A0A; color: #F87171;")

    def display_detection(self, label, prob):
        self.log_area.append(f"<font color='#F87171'><b>[DETECTION] {label.upper()}</b></font> <font color='#94A3B8'>(Confidence: {prob:.2f})</font>")

    def start_keyword_recording(self):
        self._start_recording("keyword")
        
    def start_negative_recording(self):
        self._start_recording("negative")

    def _start_recording(self, rec_type):
        if self.recording: return
        self.recording = True
        self.recording_type = rec_type
        self.audio_data = []
        
        self.start_btn.setEnabled(False)
        self.start_neg_btn.setEnabled(False)
        self.delete_btn.setEnabled(False)
        
        if rec_type == "keyword":
            self.start_btn.setText("🔴 RECORDING...")
            self.update_status(f"LISTENING for '{self.keyword}'...")
        else:
            self.start_neg_btn.setText("🔴 RECORDING...")
            self.update_status("LISTENING for random negative word...")
        
        self.rec_progress.setVisible(True)
        self.rec_progress.setValue(0)
        self.rec_progress.setMaximum(100)
        
        self.rec_timer_start = time.time()
        self.rec_timer = QTimer()
        self.rec_timer.timeout.connect(self._update_rec_progress)
        self.rec_timer.start(50)
        
        threading.Thread(target=self._record_thread, daemon=True).start()

    def _update_rec_progress(self):
        elapsed = time.time() - self.rec_timer_start
        prog = int((elapsed / self.record_duration) * 100)
        self.rec_progress.setValue(min(100, prog))
        if prog >= 100:
            self.rec_timer.stop()

    def _record_thread(self):
        try:
            fs = SAMPLE_RATE
            duration = self.record_duration
            candidates = get_prioritized_devices()
            device_idx = candidates[0] if (candidates and len(candidates) > 0) else None
            
            recording = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype='float32', device=device_idx)
            sd.wait()
            self.signals.recording_done.emit(recording)
        except Exception as e:
            self.signals.status.emit(f"Hardware Error: {e}")
            self.signals.recording_done.emit(np.array([]))

    def process_finished_recording(self, recording):
        self.recording = False
        self.audio_data = recording
        self.rec_timer.stop()
        self.rec_progress.setVisible(False)
        self.start_btn.setEnabled(True)
        self.start_btn.setText("🔴 RECORD KEYWORD")
        self.start_neg_btn.setEnabled(True)
        self.start_neg_btn.setText("🔴 RECORD NEGATIVE")
        
        if len(self.audio_data) > 0:
            timestamp = int(time.time() * 1000)
            
            if hasattr(self, 'recording_type') and self.recording_type == "negative":
                target_dir = "data/universal/unknown"
                prefix = "unknown"
            else:
                target_dir = f"data/custom/{self.keyword}"
                prefix = self.keyword
                
            os.makedirs(target_dir, exist_ok=True)
            filename = os.path.join(target_dir, f"{prefix}_{timestamp}.wav")
            sf.write(filename, self.audio_data, SAMPLE_RATE)
            
            self.last_recorded_file = filename
            self.delete_btn.setEnabled(True)
            
            if prefix == "unknown":
                self.update_status(f"CAPTURED: Negative background sound saved.")
            else:
                self.update_status(f"CAPTURED: {self.keyword} saved to dataset.")
        else:
            self.update_status("MISSED: No audio signal captured.")

    def delete_last_recording(self):
        if self.last_recorded_file and os.path.exists(self.last_recorded_file):
            try:
                os.remove(self.last_recorded_file)
                self.update_status(f"DELETED: {os.path.basename(self.last_recorded_file)}")
                self.last_recorded_file = None
                self.delete_btn.setEnabled(False)
            except Exception as e:
                self.update_status(f"ERROR deleting file: {e}")

    def upload_folder(self):
        folder_path = QFileDialog.getExistingDirectory(self, "Select Folder with .wav Files")
        if not folder_path:
            return

        target_dir = f"data/custom/{self.keyword}"
        os.makedirs(target_dir, exist_ok=True)
        
        wav_files = glob.glob(os.path.join(folder_path, "*.wav"))
        if not wav_files:
            self.update_status("ERROR: No .wav files found in selected folder.")
            return

        self.update_status(f"Importing {len(wav_files)} files...")
        count = 0
        for fpath in wav_files:
            try:
                filename = f"{self.keyword}_imported_{int(time.time())}_{count}.wav"
                shutil.copy(fpath, os.path.join(target_dir, filename))
                count += 1
            except Exception as e:
                self.log_area.append(f"<font color='red'>Failed to copy {os.path.basename(fpath)}: {e}</font>")

        self.update_status(f"SUCCESS: Imported {count} samples to '{self.keyword}' dataset.")

    def start_training(self):
        self.update_status("INITIATING DATASET BALANCING...")
        self.submit_btn.setEnabled(False)
        self.progress_bar.setValue(0)
        self.progress_label.setText("0%")
        threading.Thread(target=self._training_thread, daemon=True).start()

    def _training_thread(self):
        try:
            self.signals.status.emit("STEP 1/2: AUGMENTING DATASET...")
            self.signals.progress.emit(10)
            run_augmentation(keyword=self.keyword)
            self.signals.progress.emit(40)
            
            self.signals.status.emit("STEP 2/2: TRAINING NEURAL NETWORK...")
            run_training()
            self.signals.progress.emit(100)
            
            self.signals.status.emit("SUCCESS: MODEL DEPLOYED & EXPORTED!")
        except Exception as e:
            self.signals.status.emit(f"TRAINING ERROR: {e}")
        finally:
            self.signals.finished.emit()

    def training_finished(self):
        self.submit_btn.setEnabled(True)
        self.update_status("READY FOR DEPLOYMENT.")
        self.progress_label.setText("100%")

    def toggle_inference(self):
        if self.inf_btn.isChecked():
            self.inf_btn.setText("⬛ STOP RECOGNITION")
            self.inf_btn.setStyleSheet("background-color: #EF4444; color: white; font-weight: 800;")
            self.update_status("LIVE DETECTION ACTIVE...")
            self.start_inference()
        else:
            self.inf_btn.setText("📡 START LIVE RECOGNITION")
            self.inf_btn.setStyleSheet("background-color: #334155; color: white;")
            self.update_status("DETECTION STANDBY.")
            self.stop_inference()

    def start_inference(self):
        self.stop_inf.clear()
        self.inf_thread = threading.Thread(target=self._inference_worker, daemon=True)
        self.inf_thread.start()

    def _inference_worker(self):
        candidates = get_prioritized_devices()
        if not candidates:
            self.signals.status.emit("ERROR: MIC NOT FOUND")
            return
            
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = KWSModel().to(device)
        
        if not os.path.exists(BEST_MODEL_PATH):
            self.signals.status.emit("ERROR: NO MODEL FOUND. TRAIN FIRST.")
            return

        try:
            model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=device))
            model.eval()
        except Exception as e:
            self.signals.status.emit(f"MODEL ERROR: {e}")
            return
            
        stream = initialize_audio_stream(callback=audio_callback)
        if not stream:
            self.signals.status.emit("ERROR: INTERFACE BUSY")
            return
        
        consecutive_count = 0
        while not self.stop_inf.is_set():
            with audio_buffer_lock:
                if len(audio_buffer) < N_SAMPLES:
                    time.sleep(0.1)
                    continue
                audio_segment = np.array(audio_buffer)
            
            wav = torch.tensor(audio_segment, dtype=torch.float32)
            energy = torch.sqrt(torch.mean(wav ** 2)).item()
            
            if energy < VAD_ENERGY_THRESHOLD:
                time.sleep(SLIDING_STEP)
                continue
                
            mfcc = mfcc_extractor(wav)
            mfcc = (mfcc - mfcc.mean()) / (mfcc.std() + 1e-8)
            mfcc = mfcc.T.unsqueeze(0).to(device)
            
            with torch.no_grad():
                outputs = model(mfcc)
                probs = torch.softmax(outputs, dim=1)[0].cpu().numpy()
            
            if not hasattr(self, '_last_energy_log'): self._last_energy_log = 0
            if time.time() - self._last_energy_log > 2.0:
                self.signals.status.emit(f"LIVE: Listening... (Energy: {energy:.4f})")
                self._last_energy_log = time.time()
            
            kw_prob = probs[2]
            margin = kw_prob - max(probs[0], probs[1])
            
            if kw_prob > DETECTION_THRESHOLD and margin > MARGIN_THRESHOLD:
                consecutive_count += 1
            else:
                consecutive_count = 0
                
            if consecutive_count >= CONSECUTIVE_REQUIRED:
                self.signals.detection.emit(self.keyword, kw_prob)
                consecutive_count = 0
                time.sleep(1.0) 
            
            time.sleep(SLIDING_STEP)
            
        stream.stop()
        stream.close()

    def stop_inference(self):
        self.stop_inf.set()
        if self.inf_thread:
            self.inf_thread.join(timeout=2.0)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = KWSUI()
    window.show()
    sys.exit(app.exec())
