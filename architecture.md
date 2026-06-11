# 多模态疲劳识别 —— 完整架构流程图

## MPD-DF 四模态真实数据流程（当前实现）

```mermaid
flowchart TB
    subgraph DATA["MPD-DF Preprocessed Dataset"]
        root["data/MPD-DF/preprocessed"]
        subj["被试目录 01/02/.../50"]
        eeg_mat["MPDDF_preprocessed_ID_EEG.mat<br/>eeg_data + annotation"]
        ecg_mat["MPDDF_preprocessed_ID_ECG.mat<br/>ecg_data + annotation"]
        eog_mat["MPDDF_preprocessed_ID_EOG.mat<br/>eog_data + annotation"]
        res_mat["MPDDF_preprocessed_ID_RES.mat<br/>thor_data + annotation"]
        root --> subj
        subj --> eeg_mat
        subj --> ecg_mat
        subj --> eog_mat
        subj --> res_mat
    end

    subgraph LOAD["mpddf_dataset.py — 数据加载与切窗"]
        load_subj["load_mpddf_subject(subject_dir)"]
        load_dir["load_mpddf_directory(root_dir)"]
        canon["canonicalize_signal_array(data, fs, annotation_len)<br/>统一为 (channels, samples)"]
        norm["zscore_normalize()<br/>每通道标准化"]
        win["segment_windows()<br/>10秒窗口 / 5秒步长"]
        lab["make_window_labels()<br/>0→清醒; 1/2/3/4→疲劳; 8/9丢弃"]
        subject_data["MPDDFSubjectData<br/>eeg/ecg/eog/res windows + labels"]
        split["split_subjects()<br/>按被试划分 train/val/test"]
        dataset["MPDDFDataset.__getitem__()<br/>返回 eeg, ecg, eog, res, label"]
        loaders["DataLoader<br/>batch = (eeg, ecg, eog, res, labels)"]

        load_dir --> load_subj
        load_subj --> canon --> norm --> win --> subject_data
        load_subj --> lab --> subject_data
        subject_data --> split --> dataset --> loaders
    end

    subgraph MODEL["model.py — MPDDFFatigueNet"]
        eeg_in["EEG (B,32,5000)"]
        ecg_in["ECG (B,1,10240)"]
        eog_in["EOG (B,2,2560)"]
        res_in["RES (B,1,320)"]
        eeg_enc["SignalEncoder(32,128)"]
        ecg_enc["SignalEncoder(1,64)"]
        eog_enc["SignalEncoder(2,64)"]
        res_enc["SignalEncoder(1,64)"]
        fuse["concat → (B,320)"]
        mlp["MLP classifier<br/>Linear(320→128)→ReLU→Dropout<br/>Linear(128→64)→ReLU→Dropout<br/>Linear(64→2)"]
        logits["logits (B,2)"]

        eeg_in --> eeg_enc --> fuse
        ecg_in --> ecg_enc --> fuse
        eog_in --> eog_enc --> fuse
        res_in --> res_enc --> fuse
        fuse --> mlp --> logits
    end

    subgraph TRAIN["trainer.py / train_mpddf.py"]
        train_script["train_mpddf.py"]
        trainer["Trainer.fit(train_loader, val_loader)"]
        ckpt["best_model.pt"]
        eval["evaluate_predictions()<br/>accuracy / F1 / confusion matrix / ROC-AUC"]
        train_script --> trainer --> ckpt --> eval
    end

    DATA --> LOAD --> MODEL --> TRAIN
```

## MPD-DF 关键 API

| 文件 | API | 作用 |
|------|-----|------|
| [config.py](config.py) | `MPDDF_WINDOW_SEC`, `MPDDF_STEP_SEC`, `MPDDF_SAMPLE_RATES` | 10秒窗口、5秒步长、四模态采样率 |
| [preprocessing.py](preprocessing.py) | `canonicalize_signal_array()` | 把 `.mat` 中不同形状统一成 `(channels, samples)` |
| [preprocessing.py](preprocessing.py) | `make_window_labels()` | 0→清醒，1/2/3/4→疲劳，8/9剔除 |
| [mpddf_dataset.py](mpddf_dataset.py) | `load_mpddf_subject()` | 读取单个被试四个 `.mat` 文件并切窗 |
| [mpddf_dataset.py](mpddf_dataset.py) | `load_mpddf_directory()` | 扫描并加载全部被试目录 |
| [mpddf_dataset.py](mpddf_dataset.py) | `split_subjects()` | 按被试划分 train/val/test，避免数据泄漏 |
| [mpddf_dataset.py](mpddf_dataset.py) | `MPDDFDataset` | PyTorch Dataset，返回 `(eeg, ecg, eog, res, label)` |
| [model.py](model.py) | `MPDDFFatigueNet` | EEG+ECG+EOG+RES 四分支 1D-CNN |
| [trainer.py](trainer.py) | `Trainer` | 已兼容 `(*modalities, labels)` batch |
| [inference.py](inference.py) | `predict_modalities()` | 通用多模态推理 |
| [train_mpddf.py](train_mpddf.py) | CLI | 真实数据 dry-run / 训练 / 测试入口 |

## 运行命令

### Dry-run：只检查真实数据读取和 shape

```powershell
& D:\Python39\python.exe d:\1dcnn\train_mpddf.py `
  --data-dir "D:\1dcnn\data\MPD-DF\preprocessed" `
  --dry-run `
  --max-subjects 3 `
  --batch-size 2
```

期望 batch shape：

```text
EEG: (B, 32, 5000)
ECG: (B, 1, 10240)
EOG: (B, 2, 2560)
RES: (B, 1, 320)
labels: (B,)
```

### 小规模冒烟训练

```powershell
& D:\Python39\python.exe d:\1dcnn\train_mpddf.py `
  --data-dir "D:\1dcnn\data\MPD-DF\preprocessed" `
  --max-subjects 3 `
  --max-windows-per-subject 16 `
  --epochs 1 `
  --batch-size 4
```

### 正式训练

```powershell
& D:\Python39\python.exe d:\1dcnn\train_mpddf.py `
  --data-dir "D:\1dcnn\data\MPD-DF\preprocessed" `
  --epochs 30 `
  --batch-size 8
```

注意：正式训练不要使用 `--max-windows-per-subject`，否则只会训练子集。

---

## 原三模态原型流程

原来的 `MultimodalFatigueNet`、`demo.py` 和全部三模态测试仍保留，用于模拟数据和基础架构验证。
