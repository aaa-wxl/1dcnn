"""
多模态疲劳识别神经网络。

结构（参考 plan.md）：
    EEG  [B, C_eeg, T]  ── SignalEncoder(in=C_eeg, out=128)  ── feat [B, 128]
    ECG  [B, 1, T]      ── SignalEncoder(in=1, out=64)       ── feat [B, 64]
    Resp [B, 1, T]      ── SignalEncoder(in=1, out=64)       ── feat [B, 64]
                                        │
                              concat → [B, 256]
                                  │
                    Linear(256→128) + ReLU + Dropout(0.5)
                    Linear(128→64)  + ReLU + Dropout(0.3)
                    Linear(64→num_classes)
                                  │
                               logits
"""

import torch
import torch.nn as nn

from config import (
    EEG_ENCODER_OUT,
    ECG_ENCODER_OUT,
    RESP_ENCODER_OUT,
    EOG_ENCODER_OUT,
    RES_ENCODER_OUT,
    FUSION_DIM,
    NUM_CLASSES,
    DROPOUT1,
    DROPOUT2,
    EEG_CHANNELS,
    ECG_CHANNELS,
    RESP_CHANNELS,
    EOG_CHANNELS,
    RES_CHANNELS,
)


class SignalEncoder(nn.Module):
    """单模态 1D-CNN 编码器。

    对单个生理信号分支进行特征提取：
        Conv1d(in, 32, k=7, p=3) → BN → ReLU → MaxPool(2)
        Conv1d(32, 64, k=5, p=2) → BN → ReLU → MaxPool(2)
        Conv1d(64, out, k=3, p=1) → BN → ReLU → AdaptiveAvgPool(1)

    参数
    ----------
    in_channels : int
        输入通道数（如 EEG 32 通道，ECG 1 通道）。
    out_dim : int
        输出特征维度（如 EEG: 128，ECG: 64）。
    """

    def __init__(self, in_channels, out_dim=64):
        super().__init__()

        self.net = nn.Sequential(
            # Block 1
            nn.Conv1d(in_channels, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=False),
            nn.MaxPool1d(kernel_size=2),

            # Block 2
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=False),
            nn.MaxPool1d(kernel_size=2),

            # Block 3
            nn.Conv1d(64, out_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(out_dim),
            nn.ReLU(inplace=False),

            # Global pooling
            nn.AdaptiveAvgPool1d(1),
        )

    def forward(self, x):
        """前向传播。

        参数
        ----------
        x : torch.Tensor, shape (B, C, T)
            输入信号。

        返回
        -------
        feats : torch.Tensor, shape (B, out_dim)
            提取的特征向量。
        """
        x = self.net(x)
        x = x.squeeze(-1)  # [B, out_dim]
        return x


class MultimodalFatigueNet(nn.Module):
    """多模态疲劳识别网络。

    三个 SignalEncoder 分支（EEG、ECG、Resp）→ concat → MLP 分类器。

    参数
    ----------
    eeg_channels : int
        EEG 通道数。
    num_classes : int
        分类数（2 或 3）。
    eeg_out : int
        EEG 编码器输出维度。
    ecg_out : int
        ECG 编码器输出维度。
    resp_out : int
        Resp 编码器输出维度。
    dropout1 : float
        分类器第一层 Dropout 率。
    dropout2 : float
        分类器第二层 Dropout 率。
    """

    def __init__(
        self,
        eeg_channels=EEG_CHANNELS,
        num_classes=NUM_CLASSES,
        eeg_out=EEG_ENCODER_OUT,
        ecg_out=ECG_ENCODER_OUT,
        resp_out=RESP_ENCODER_OUT,
        dropout1=DROPOUT1,
        dropout2=DROPOUT2,
    ):
        super().__init__()

        self.eeg_encoder = SignalEncoder(in_channels=eeg_channels, out_dim=eeg_out)
        self.ecg_encoder = SignalEncoder(in_channels=ECG_CHANNELS, out_dim=ecg_out)
        self.resp_encoder = SignalEncoder(in_channels=RESP_CHANNELS, out_dim=resp_out)

        fusion_dim = eeg_out + ecg_out + resp_out

        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, 128),
            nn.ReLU(inplace=False),
            nn.Dropout(dropout1),

            nn.Linear(128, 64),
            nn.ReLU(inplace=False),
            nn.Dropout(dropout2),

            nn.Linear(64, num_classes),
        )

    def forward(self, eeg, ecg, resp):
        """前向传播。

        参数
        ----------
        eeg : torch.Tensor, shape (B, eeg_channels, T)
            EEG 窗口数据。
        ecg : torch.Tensor, shape (B, 1, T)
            ECG 窗口数据。
        resp : torch.Tensor, shape (B, 1, T)
            Resp 窗口数据。

        返回
        -------
        logits : torch.Tensor, shape (B, num_classes)
            分类 logits（未经过 softmax）。
        """
        eeg_feat = self.eeg_encoder(eeg)
        ecg_feat = self.ecg_encoder(ecg)
        resp_feat = self.resp_encoder(resp)

        fused_feat = torch.cat([eeg_feat, ecg_feat, resp_feat], dim=1)

        logits = self.classifier(fused_feat)
        return logits


class MPDDFFatigueNet(nn.Module):
    """MPD-DF 四模态疲劳识别网络。

    分支结构：EEG、ECG、EOG、RES 各自经过 SignalEncoder，
    特征拼接后由 MLP 输出二分类或多分类 logits。
    """

    def __init__(
        self,
        eeg_channels=EEG_CHANNELS,
        ecg_channels=ECG_CHANNELS,
        eog_channels=EOG_CHANNELS,
        res_channels=RES_CHANNELS,
        num_classes=NUM_CLASSES,
        eeg_out=EEG_ENCODER_OUT,
        ecg_out=ECG_ENCODER_OUT,
        eog_out=EOG_ENCODER_OUT,
        res_out=RES_ENCODER_OUT,
        dropout1=DROPOUT1,
        dropout2=DROPOUT2,
    ):
        super().__init__()

        self.eeg_encoder = SignalEncoder(in_channels=eeg_channels, out_dim=eeg_out)
        self.ecg_encoder = SignalEncoder(in_channels=ecg_channels, out_dim=ecg_out)
        self.eog_encoder = SignalEncoder(in_channels=eog_channels, out_dim=eog_out)
        self.res_encoder = SignalEncoder(in_channels=res_channels, out_dim=res_out)

        fusion_dim = eeg_out + ecg_out + eog_out + res_out

        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, 128),
            nn.ReLU(inplace=False),
            nn.Dropout(dropout1),

            nn.Linear(128, 64),
            nn.ReLU(inplace=False),
            nn.Dropout(dropout2),

            nn.Linear(64, num_classes),
        )

    def forward(self, eeg, ecg, eog, res):
        """前向传播。

        支持 MPD-DF 各模态原始采样率下的不同时间长度：
        EEG 5000、ECG 10240、EOG 2560、RES 320（10秒窗口）。
        """
        eeg_feat = self.eeg_encoder(eeg)
        ecg_feat = self.ecg_encoder(ecg)
        eog_feat = self.eog_encoder(eog)
        res_feat = self.res_encoder(res)

        fused_feat = torch.cat(
            [eeg_feat, ecg_feat, eog_feat, res_feat], dim=1
        )
        logits = self.classifier(fused_feat)
        return logits
