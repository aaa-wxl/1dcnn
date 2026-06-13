1. 给 MPD-DF 加基础滤波：EEG 0.3-35 或 1-40 Hz + 50 Hz notch
2. 加 class weight 或 WeightedRandomSampler
3. 日志里增加 fatigue precision/recall/F1、balanced accuracy、PR-AUC
4. checkpoint 不只按 val_loss，也记录 val_f1 / val_auc 最优模型
5. 再考虑升级模型：多尺度 CNN、频带特征、attention/Transformer、模态 dropout

先做34