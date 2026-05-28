# ============================================================================
# EXTERNAL VALIDATION: INCART DATASET
# Model: VGG16 + CWT (trained on MIT-BIH)
# New Dataset: St. Petersburg INCART (PhysioNet)
# Classes: N, LBBB, RBBB, PAC, PVC, VF
# ============================================================================
# WHY INCART:
#   - Beat-level annotations (same WFDB format as MIT-BIH)
#   - Direct label mapping: N->N, L->LBBB, R->RBBB, A/J/S->PAC, V/E->PVC
#   - 75 recordings, 12-lead, 257 Hz
#   - Freely available on PhysioNet (no registration needed)
# ============================================================================

# STEP 0: INSTALL
# !pip install wfdb PyWavelets scipy -q

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import cv2
import pywt
import wfdb
from scipy.signal import resample
from tqdm import tqdm
import tensorflow as tf
from tensorflow.keras.models import load_model
from sklearn.metrics import (classification_report, confusion_matrix,
                              accuracy_score, f1_score)
import warnings
warnings.filterwarnings('ignore')

print(f"TensorFlow: {tf.__version__}")
print(f"GPU: {tf.config.list_physical_devices('GPU')}")

# ============================================================================
# STEP 1: CONFIGURATION  (must match your MIT-BIH training config exactly)
# ============================================================================

class Config:
    # ---- CHANGE THIS to your uploaded model path ----
    MODEL_PATH = '/kaggle/input/your-model-folder/VGG16_best.h5'

    TARGET_CLASSES = ['N', 'LBBB', 'RBBB', 'PAC', 'PVC', 'VF']
    NUM_CLASSES = 6

    # MIT-BIH training used these same symbol mappings
    SYMBOL_TO_CLASS = {
        'N': 'N', 'e': 'N', 'j': 'N',
        'L': 'LBBB',
        'R': 'RBBB',
        'A': 'PAC', 'a': 'PAC', 'J': 'PAC', 'S': 'PAC',
        'V': 'PVC', 'E': 'PVC',
        '!': 'VF', '[': 'VF', ']': 'VF',
    }

    # CWT parameters (must match training exactly)
    CWT_SCALES   = np.arange(1, 128)
    CWT_WAVELET  = 'morl'
    TRAIN_SR     = 360       # MIT-BIH sampling rate (model was trained at this rate)
    INCART_SR    = 257       # INCART native sampling rate
    WINDOW_SIZE  = 256       # samples per beat (at TRAIN_SR after resampling)
    IMAGE_SIZE   = (224, 224)

    # INCART has 12 leads; Lead II (channel 1) matches MLII used in MIT-BIH training
    LEAD_CHANNEL = 1

    OUTPUT_DIR   = '/kaggle/working/incart_validation'

os.makedirs(Config.OUTPUT_DIR, exist_ok=True)

# ============================================================================
# STEP 2: CWT PREPROCESSING  (identical to training pipeline)
# ============================================================================

def beat_to_cwt_image(segment_1d, sampling_rate=360):
    """Convert a 1D beat segment to a 224x224 RGB CWT scalogram."""
    coefficients, _ = pywt.cwt(
        segment_1d,
        Config.CWT_SCALES,
        Config.CWT_WAVELET,
        sampling_period=1.0 / sampling_rate
    )
    scalogram = np.abs(coefficients)
    scalogram_db = 20 * np.log10(scalogram + 1e-10)

    smin, smax = scalogram_db.min(), scalogram_db.max()
    if smax > smin:
        scalogram_norm = ((scalogram_db - smin) / (smax - smin) * 255).astype(np.uint8)
    else:
        scalogram_norm = np.zeros_like(scalogram_db, dtype=np.uint8)

    resized  = cv2.resize(scalogram_norm, Config.IMAGE_SIZE, interpolation=cv2.INTER_LINEAR)
    rgb_img  = cv2.cvtColor(resized, cv2.COLOR_GRAY2RGB)
    return rgb_img  # shape (224, 224, 3), dtype uint8

# ============================================================================
# STEP 3: EXTRACT BEATS FROM INCART
# ============================================================================

def get_incart_records():
    """INCART has 75 records named I01..I75."""
    return [f'I{i:02d}' for i in range(1, 76)]

def extract_incart_beats(record_name, window_size=256):
    """
    Download one INCART record and extract labelled beat segments.
    Resamples each beat from 257 Hz -> 360 Hz to match training conditions.
    Returns list of (segment_360hz, class_label) tuples.
    """
    try:
        record = wfdb.rdrecord(record_name, pn_dir='incartdb/1.0.0')
        annot  = wfdb.rdann(record_name, 'atr', pn_dir='incartdb/1.0.0')
    except Exception as e:
        print(f"  Skipping {record_name}: {e}")
        return []

    signal  = record.p_signal[:, Config.LEAD_CHANNEL]  # Lead II
    sr_orig = record.fs                                  # 257 Hz

    beats = []
    half  = window_size // 2

    for sample_idx, symbol in zip(annot.sample, annot.symbol):
        if symbol not in Config.SYMBOL_TO_CLASS:
            continue

        start = sample_idx - half
        end   = sample_idx + half
        if start < 0 or end > len(signal):
            continue

        segment = signal[start:end]  # 256 samples @ 257 Hz

        # Resample to MIT-BIH training rate so temporal scale matches training
        n_new             = int(len(segment) * Config.TRAIN_SR / sr_orig)
        segment_resampled = resample(segment, n_new)

        # Trim or pad to exactly window_size
        if len(segment_resampled) >= window_size:
            segment_resampled = segment_resampled[:window_size]
        else:
            segment_resampled = np.pad(
                segment_resampled,
                (0, window_size - len(segment_resampled)),
                mode='edge'
            )

        class_label = Config.SYMBOL_TO_CLASS[symbol]
        beats.append((segment_resampled, class_label))

    return beats

# ============================================================================
# STEP 4: COLLECT ALL BEATS
# ============================================================================

print("="*70)
print("EXTRACTING BEATS FROM INCART DATABASE")
print("="*70)

records      = get_incart_records()
all_segments = []
all_labels   = []
class_counts = {c: 0 for c in Config.TARGET_CLASSES}

for rec in tqdm(records, desc="INCART records"):
    beats = extract_incart_beats(rec)
    for seg, lbl in beats:
        all_segments.append(seg)
        all_labels.append(lbl)
        class_counts[lbl] += 1

print(f"\nTotal beats extracted: {len(all_segments)}")
print("\nClass distribution:")
for cls in Config.TARGET_CLASSES:
    print(f"  {cls:<8}: {class_counts[cls]:>6,}")

available_classes = [c for c in Config.TARGET_CLASSES if class_counts[c] > 0]
missing_classes   = [c for c in Config.TARGET_CLASSES if class_counts[c] == 0]
if missing_classes:
    print(f"\n* Classes not found in INCART: {missing_classes}")
    print( "  Metrics reported on available classes only.")

# ============================================================================
# STEP 5: CONVERT BEATS -> CWT IMAGES
# ============================================================================

print("\n" + "="*70)
print("GENERATING CWT SCALOGRAMS")
print("="*70)

images = []
for seg in tqdm(all_segments, desc="CWT conversion"):
    img = beat_to_cwt_image(seg, sampling_rate=Config.TRAIN_SR)
    images.append(img)

X = np.array(images, dtype=np.float32) / 255.0  # same rescale as training
y_true_str = np.array(all_labels)

class_index = {c: i for i, c in enumerate(Config.TARGET_CLASSES)}
y_true      = np.array([class_index[l] for l in y_true_str])

print(f"X shape : {X.shape}")
print(f"y shape : {y_true.shape}")

# ============================================================================
# STEP 6: LOAD MODEL AND PREDICT
# ============================================================================

print("\n" + "="*70)
print("LOADING MODEL")
print("="*70)

model = load_model(Config.MODEL_PATH)
print(f"Model loaded: {Config.MODEL_PATH}")
print(f"  Input  : {model.input_shape}")
print(f"  Output : {model.output_shape}")

print("\nRunning predictions...")
y_pred_probs = model.predict(X, batch_size=32, verbose=1)
y_pred       = np.argmax(y_pred_probs, axis=1)

# ============================================================================
# STEP 7: EVALUATION METRICS
# ============================================================================

print("\n" + "="*70)
print("VALIDATION RESULTS - INCART DATASET")
print("="*70)

avail_idx = [class_index[c] for c in available_classes]
acc = accuracy_score(y_true, y_pred)
f1  = f1_score(y_true, y_pred, average='macro', labels=avail_idx)

print(f"\nOverall Accuracy : {acc*100:.2f}%")
print(f"Macro F1-Score   : {f1*100:.2f}%")

print("\nDetailed Classification Report:")
print(classification_report(
    y_true, y_pred,
    labels=avail_idx,
    target_names=available_classes,
    digits=4
))

# ============================================================================
# STEP 8: CONFUSION MATRIX
# ============================================================================

cm = confusion_matrix(y_true, y_pred, labels=avail_idx)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=available_classes,
            yticklabels=available_classes)
plt.title('Confusion Matrix\nVGG16+CWT (MIT-BIH trained) on INCART',
          fontsize=13, fontweight='bold')
plt.ylabel('True Label', fontsize=11)
plt.xlabel('Predicted Label', fontsize=11)
plt.tight_layout()
cm_path = os.path.join(Config.OUTPUT_DIR, 'incart_confusion_matrix.png')
plt.savefig(cm_path, dpi=300, bbox_inches='tight')
plt.show()
print(f"Saved: {cm_path}")

# ============================================================================
# STEP 9: PER-CLASS BAR CHART
# ============================================================================

report_dict = classification_report(
    y_true, y_pred,
    labels=avail_idx,
    target_names=available_classes,
    digits=4,
    output_dict=True
)

metrics_df = pd.DataFrame({
    'Class'    : available_classes,
    'Precision': [report_dict[c]['precision'] * 100 for c in available_classes],
    'Recall'   : [report_dict[c]['recall']    * 100 for c in available_classes],
    'F1-Score' : [report_dict[c]['f1-score']  * 100 for c in available_classes],
    'Support'  : [int(report_dict[c]['support']) for c in available_classes],
})

fig, ax = plt.subplots(figsize=(10, 5))
x = np.arange(len(available_classes))
w = 0.25
ax.bar(x - w, metrics_df['Precision'], w, label='Precision', color='steelblue')
ax.bar(x,     metrics_df['Recall'],    w, label='Recall',    color='darkorange')
ax.bar(x + w, metrics_df['F1-Score'],  w, label='F1-Score',  color='green')
ax.set_xticks(x)
ax.set_xticklabels(available_classes, fontsize=11)
ax.set_ylabel('Score (%)', fontsize=11)
ax.set_ylim(0, 110)
ax.set_title('Per-Class Performance - INCART External Validation',
             fontsize=13, fontweight='bold')
ax.legend()
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
bar_path = os.path.join(Config.OUTPUT_DIR, 'incart_perclass_metrics.png')
plt.savefig(bar_path, dpi=300, bbox_inches='tight')
plt.show()
print(f"Saved: {bar_path}")

# ============================================================================
# STEP 10: SAVE RESULTS CSV
# ============================================================================

macro_row    = ['Macro Avg',
                report_dict['macro avg']['precision']    * 100,
                report_dict['macro avg']['recall']       * 100,
                report_dict['macro avg']['f1-score']     * 100,
                len(y_true)]
weighted_row = ['Weighted Avg',
                report_dict['weighted avg']['precision'] * 100,
                report_dict['weighted avg']['recall']    * 100,
                report_dict['weighted avg']['f1-score']  * 100,
                len(y_true)]

summary_df = pd.concat([
    metrics_df,
    pd.DataFrame([macro_row,    weighted_row],
                 columns=['Class','Precision','Recall','F1-Score','Support'])
], ignore_index=True)

csv_path = os.path.join(Config.OUTPUT_DIR, 'incart_validation_results.csv')
summary_df.to_csv(csv_path, index=False)
print(f"Saved: {csv_path}")

# ============================================================================
# FINAL SUMMARY
# ============================================================================

print("\n" + "="*70)
print("INCART EXTERNAL VALIDATION COMPLETE")
print("="*70)
print(f"  Model   : VGG16+CWT trained on MIT-BIH")
print(f"  Dataset : INCART ({len(y_true):,} beats from {len(records)} records)")
print(f"  Accuracy: {acc*100:.2f}%")
print(f"  Macro F1: {f1*100:.2f}%")
if missing_classes:
    print(f"  Note    : {missing_classes} absent in INCART (excluded from metrics)")
print(f"\nOutputs: {Config.OUTPUT_DIR}")
print("  incart_confusion_matrix.png")
print("  incart_perclass_metrics.png")
print("  incart_validation_results.csv")
