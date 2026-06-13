"""
全局配置常量。

第一版不包含数据集路径，所有参数均可通过环境变量覆盖。
"""

import os

# ============================================================================
# 信号采集参数
# ============================================================================

FS = 250  # 统一采样率 (Hz)

# ============================================================================
# 窗口参数
# ============================================================================

WINDOW_SEC = 8         # 窗口长度 (秒)
STEP_SEC = 2           # 滑动步长 (秒)
WINDOW_SAMPLES = WINDOW_SEC * FS  # 窗口采样点数：2000
STEP_SAMPLES = STEP_SEC * FS      # 步长采样点数：500

# ============================================================================
# 通道数
# ============================================================================

EEG_CHANNELS = 32      # EEG 通道数（可配置）
ECG_CHANNELS = 1       # ECG 通道数
RESP_CHANNELS = 1      # 呼吸通道数
EOG_CHANNELS = 2       # MPD-DF EOG 通道数
RES_CHANNELS = 1       # MPD-DF 胸腔呼吸努力通道数

# ============================================================================
# 滤波器参数
# ============================================================================

# EEG 滤波
EEG_BANDPASS_LOW = 1.0
EEG_BANDPASS_HIGH = 45.0
NOTCH_FREQ = 50.0      # 陷波频率（中国：50 Hz；美国：60 Hz）
FILTER_ORDER = 4

# ECG 滤波
ECG_BANDPASS_LOW = 0.5
ECG_BANDPASS_HIGH = 40.0

# Resp / RES 滤波
RESP_BANDPASS_LOW = 0.1
RESP_BANDPASS_HIGH = 2.0

# EOG 滤波
EOG_BANDPASS_LOW = 0.1
EOG_BANDPASS_HIGH = 30.0

# ============================================================================
# 模型参数
# ============================================================================

EEG_ENCODER_OUT = 128  # EEG 编码器输出维度
ECG_ENCODER_OUT = 64   # ECG 编码器输出维度
RESP_ENCODER_OUT = 64  # Resp 编码器输出维度
EOG_ENCODER_OUT = 64   # MPD-DF EOG 编码器输出维度
RES_ENCODER_OUT = 64   # MPD-DF RES 编码器输出维度
FUSION_DIM = EEG_ENCODER_OUT + ECG_ENCODER_OUT + RESP_ENCODER_OUT  # 256
MPDDF_FUSION_DIM = (
    EEG_ENCODER_OUT + ECG_ENCODER_OUT + EOG_ENCODER_OUT + RES_ENCODER_OUT
)  # 320

NUM_CLASSES = 2        # 分类数：2（清醒/疲劳）或 3（清醒/轻度/重度）
DROPOUT1 = 0.5         # 分类器第一层 Dropout
DROPOUT2 = 0.3         # 分类器第二层 Dropout

# ============================================================================
# 训练参数
# ============================================================================

BATCH_SIZE = 32
MAX_EPOCHS = 100
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-5
EARLY_STOP_PATIENCE = 10
LR_SCHEDULER_PATIENCE = 5
LR_SCHEDULER_FACTOR = 0.5

# ============================================================================
# MPD-DF 数据集参数
# ============================================================================

MPDDF_WINDOW_SEC = 10
MPDDF_STEP_SEC = 5

MPDDF_SAMPLE_RATES = {
    "eeg": 500,
    "ecg": 1024,
    "eog": 256,
    "res": 32,
}

MPDDF_EEG_BANDPASS_LOW = 0.3
MPDDF_EEG_BANDPASS_HIGH = 35.0
MPDDF_EEG_NOTCH_FREQ = 50.0

MPDDF_VARIABLES = {
    "eeg": "eeg_data",
    "ecg": "ecg_data",
    "eog": "eog_data",
    "res": "thor_data",
    "annotation": "annotation",
}

MPDDF_FATIGUE_LABELS = frozenset({1, 2, 3, 4})
MPDDF_DISCARD_LABELS = frozenset({8, 9})
MPDDF_VALID_LABELS = frozenset({0, 1, 2, 3, 4})

# ============================================================================
# 路径
# ============================================================================

CHECKPOINT_DIR = os.environ.get("CHECKPOINT_DIR", "./checkpoints")
LOG_DIR = os.environ.get("LOG_DIR", "./logs")
