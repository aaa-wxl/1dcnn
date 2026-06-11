## Why

多模态生理信号（EEG脑电 + ECG心电 + Resp呼吸）疲劳识别是无人机驾驶员状态监控系统的核心感知模块。当前项目仅有架构设计文档（plan.md），缺少可运行的神经网络代码。本变更实现第一版 1D-CNN 多模态疲劳识别模型，提供从数据预处理到推理的完整管线，为后续接入提醒 Agent 和飞行表现事件融合奠定基础。

## What Changes

- 新增 **模型模块**：`SignalEncoder`（1D-CNN 编码器）和 `MultimodalFatigueNet`（三模态融合 + MLP 分类器），支持 2/3 分类
- 新增 **配置系统**：统一管理超参数、采样率、窗口大小等常量
- 新增 **数据预处理**：带通滤波、陷波滤波、z-score 标准化、滑动窗口切片
- 新增 **训练器**：训练循环、验证、早停、checkpoint 保存
- 新增 **推理接口**：加载模型权重，输出 fatigue_prob 概率
- 新增 **评估工具**：混淆矩阵、F1-score、ROC 曲线

## Capabilities

### New Capabilities

- `model-architecture`: 多模态 1D-CNN 网络结构（SignalEncoder + MultimodalFatigueNet），支持可配置的输入通道数和分类数
- `data-preprocessing`: 生理信号预处理管线（滤波、标准化、窗口切片），支持 EEG/ECG/Resp 三种模态
- `training-pipeline`: 训练与验证循环，包含早停、checkpoint、学习率调度
- `inference-api`: 推理接口，加载训练好的模型输出疲劳概率

### Modified Capabilities

<!-- 新项目，没有已有 capability 需要修改 -->

## Impact

- **依赖**：基于现有 PyTorch 2.8.0、scipy、numpy 环境，无需额外安装（所有依赖已就位）
- **代码**：新增 `d:\1dcnn\` 下约 6-8 个 Python 文件，纯增量，不影响任何已有代码
- **数据集**：第一版不包含数据集加载器（DataLoader），使用占位接口，后续变更补充
