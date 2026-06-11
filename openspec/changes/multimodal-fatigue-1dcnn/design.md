## Context

当前项目仅有 `plan.md` 作为架构设计文档，无任何代码。需要实现一个基于 1D-CNN 的多模态生理信号疲劳识别网络。环境已具备 PyTorch 2.8.0、scipy 1.13.1、numpy 等依赖。

约束：
- 第一版不包含数据集加载器（后续变更补充）
- 使用现有 Python 环境，不引入新依赖
- 模型需同时支持原始波形输入和手工特征输入两种模式

## Goals / Non-Goals

**Goals:**
- 实现 `SignalEncoder`（1D-CNN）和 `MultimodalFatigueNet`（三模态融合）
- 提供完整的信号预处理管线（滤波、标准化、窗口切片）
- 提供训练器（训练/验证循环、早停、checkpoint）
- 提供推理接口（加载权重 → 输出 fatigue_prob）
- 代码遵循不可变模式和单一职责原则

**Non-Goals:**
- 不实现数据集加载器（DataLoader）—— 占位接口
- 不做 ICA 伪迹去除
- 不做超参数搜索（使用 plan.md 中的默认值）
- 不接入提醒 Agent（后续变更）
- 不做 Transformer / Attention 变体

## Decisions

### 1. 框架选择：PyTorch

| 选项 | 理由 | 结论 |
|------|------|------|
| PyTorch 2.8 | 环境已安装，plan.md 示例代码基于 PyTorch | ✅ 采用 |
| TensorFlow | 未安装，需额外配置 | ❌ 拒绝 |

### 2. 文件组织：按功能拆分

```
d:\1dcnn\
├── config.py          # 超参数、路径常量
├── model.py           # SignalEncoder + MultimodalFatigueNet
├── preprocessing.py   # 滤波、标准化、窗口切片
├── trainer.py         # 训练循环、验证、早停
├── inference.py       # 推理接口
├── utils.py           # 指标计算（混淆矩阵、F1等）
└── plan.md            # 设计文档（已有）
```

每个文件 150-300 行，遵循 common/coding-style.md 的小文件原则。

### 3. 模型架构：完全遵循 plan.md

```
EEG [B, C_eeg, T] ──→ SignalEncoder(in=C_eeg, out=128) ──→ feat [B,128]
ECG [B, 1, T]     ──→ SignalEncoder(in=1, out=64)      ──→ feat [B,64]
Resp [B, 1, T]    ──→ SignalEncoder(in=1, out=64)      ──→ feat [B,64]
                                                               │
                              concat → [B, 256] ←──────────────┘
                                  │
                           Linear(256→128) + ReLU + Dropout(0.5)
                           Linear(128→64)  + ReLU + Dropout(0.3)
                           Linear(64→num_classes)
                                  │
                               logits [B, num_classes]
```

**SignalEncoder 内部结构**（与 plan.md 完全一致）：
```
Conv1d(in, 32, k=7, p=3) → BN → ReLU → MaxPool1d(2)
Conv1d(32, 64, k=5, p=2) → BN → ReLU → MaxPool1d(2)
Conv1d(64, out, k=3, p=1) → BN → ReLU → AdaptiveAvgPool1d(1)
```

**替代方案考虑**：
- 更深的 ResNet-1D：数据量未知时容易过拟合，留给第二版
- 手工特征 + MLP：可解释性好但需要额外特征提取模块，作为未来选项

### 4. 数据预处理策略

| 信号 | 处理步骤 | 参数 |
|------|---------|------|
| EEG | 带通滤波 → 陷波滤波 → z-score标准化 | 1-45 Hz, 50 Hz notch |
| ECG | 带通滤波 → z-score标准化 | 0.5-40 Hz |
| Resp | 带通滤波 → z-score标准化 | 0.1-2 Hz |

滑动窗口默认值：`window_sec=8`, `step_sec=2`，采样率 `fs=250 Hz`。

### 5. 训练配置

| 参数 | 值 | 说明 |
|------|---|------|
| loss | CrossEntropyLoss | 二分类/多分类均适用 |
| optimizer | Adam | lr=1e-3 |
| scheduler | ReduceLROnPlateau | patience=5, factor=0.5 |
| early_stop | patience=10 | 基于 val_loss |
| batch_size | 32 | 可配置 |
| max_epochs | 100 | 可配置 |

## Risks / Trade-offs

| 风险 | 缓解措施 |
|------|---------|
| 无真实数据验证模型收敛性 | 训练器内置合成数据测试（随机波形→过拟合测试）确保管线可运行 |
| 通道数不匹配（EEG 可能是 32 也可能是其他） | `config.py` 中参数化，不硬编码 |
| 数据少时 1D-CNN 过拟合 | Dropout(0.5/0.3) + 早停 + 未来支持手工特征+MLP 方案 |
| 窗口边界效应导致标签错位 | preprocessing 明确文档化窗口-标签对齐规则 |
