## 1. 基础设施

- [x] 1.1 创建 `config.py`：定义所有超参数常量（采样率、窗口大小、步长、滤波器参数、训练参数）

## 2. 数据预处理

- [x] 2.1 实现带通滤波器 `bandpass_filter()`（基于 scipy Butterworth）
- [x] 2.2 实现陷波滤波器 `notch_filter()`（去除 50/60 Hz 工频干扰）
- [x] 2.3 实现通道级 z-score 标准化 `zscore_normalize()`
- [x] 2.4 实现滑动窗口切片 `segment_windows()`
- [x] 2.5 编写预处理模块的单元测试，验证滤波效果和输出形状

## 3. 模型结构

- [x] 3.1 实现 `SignalEncoder` 类（1D-CNN 编码器，支持可配置输入通道数和输出维度）
- [x] 3.2 实现 `MultimodalFatigueNet` 类（三模态融合 + MLP 分类器）
- [x] 3.3 编写模型单元测试：验证各模块输入输出形状、前向传播不修改输入张量

## 4. 训练管线

- [x] 4.1 实现 `Trainer` 类：训练循环、验证循环、loss 记录
- [x] 4.2 实现早停机制：patience 个 epoch 无改善则停止，恢复最佳权重
- [x] 4.3 实现 checkpoint 保存与加载
- [x] 4.4 集成 ReduceLROnPlateau 学习率调度
- [x] 4.5 编写训练器测试：用合成随机数据验证训练循环可收敛（过拟合小批量测试）

## 5. 推理接口

- [x] 5.1 实现 `load_model()`：从 checkpoint 恢复模型权重
- [x] 5.2 实现 `predict()`：批量推理，返回 softmax 概率
- [x] 5.3 实现 `predict_single()`：单样本推理，返回 fatigue_prob 和 predicted_class
- [x] 5.4 编写推理接口测试

## 6. 辅助工具与集成验证

- [x] 6.1 实现 `utils.py`：计算准确率、F1-score、混淆矩阵
- [x] 6.2 端到端集成测试：合成数据 → 预处理 → 窗口切片 → 训练 → 推理 → 输出疲劳概率
