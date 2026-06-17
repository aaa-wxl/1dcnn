# 验证集阈值搜索与 Class Weight Power 实施计划

> **给执行代理的要求：** 实施本计划时必须使用 `superpowers:subagent-driven-development`（推荐）或 `superpowers:executing-plans`，按任务逐项执行。步骤使用 checkbox（`- [ ]`）格式，方便跟踪进度。

**目标：** 给 MPD-DF 训练流程加入验证集阈值搜索，并加入更温和的 `class-weight-power` 参数，让疲劳识别在 recall 和 precision 之间取得更合理的平衡。

**架构：** 训练主流程基本不变，只调整 class weight 的强度。训练结束后，先在验证集上收集疲劳概率，搜索最佳疲劳判定阈值，再用该阈值评估测试集，而不是固定使用 `argmax`。本次改动优先集中在 `train_mpddf.py`，保持范围清晰。

**技术栈：** Python、PyTorch、NumPy、现有 `utils.evaluate_predictions`、pytest。

---

## 文件范围

- 修改：`train_mpddf.py`
  - 增加 `--class-weight-power` 参数。
  - 增加验证集阈值搜索辅助函数。
  - 使用验证集选出的 threshold 评估测试集。
  - 打印最终选择的 threshold 和验证集指标。
- 修改：`tests/test_train_mpddf.py`
  - 增加 class weight power 测试。
  - 增加 threshold search 测试。
  - 增加基于 threshold 的评估测试。
- 不修改：`trainer.py`
  - `Trainer(class_weights=...)` 已经存在，继续接收 tensor 即可。
- 不修改：`model.py`
  - 本次不改模型结构。

---

### 任务 1：增加 Class Weight Power 测试

**文件：**
- 修改：`tests/test_train_mpddf.py`

- [ ] **步骤 1：先写一个失败测试，验证 class weight 可以被 power 软化**

在现有 `test_compute_class_weights_from_training_subjects` 测试下面加入：

```python
def test_compute_class_weights_supports_power():
    subject = train_mpddf.MPDDFSubjectData(
        subject_id="01",
        eeg=np.zeros((4, 32, 5000), dtype=np.float32),
        ecg=np.zeros((4, 1, 10240), dtype=np.float32),
        eog=np.zeros((4, 2, 2560), dtype=np.float32),
        res=np.zeros((4, 1, 320), dtype=np.float32),
        labels=np.asarray([0, 0, 0, 1], dtype=np.int64),
    )

    weights = train_mpddf._compute_class_weights([subject], power=0.5)

    expected = torch.sqrt(torch.tensor([4 / 6, 2.0], dtype=torch.float32))
    assert torch.allclose(weights, expected)
```

- [ ] **步骤 2：运行测试，确认它失败**

运行：

```powershell
& D:\Python39\python.exe -m pytest tests\test_train_mpddf.py::test_compute_class_weights_supports_power -q
```

预期结果：

```text
TypeError: _compute_class_weights() got an unexpected keyword argument 'power'
```

- [ ] **步骤 3：实现最小 class-weight power 支持**

在 `train_mpddf.py` 中，把 `_compute_class_weights` 替换为：

```python
def _compute_class_weights(subjects, num_classes=NUM_CLASSES, power=1.0):
    labels = np.concatenate([subject.labels for subject in subjects])
    counts = np.bincount(labels, minlength=num_classes)[:num_classes]
    total = int(np.sum(counts))
    weights = np.ones(num_classes, dtype=np.float32)
    nonzero = counts > 0
    weights[nonzero] = total / (num_classes * counts[nonzero])
    weights = np.power(weights, power).astype(np.float32, copy=False)
    return torch.tensor(weights, dtype=torch.float32)
```

- [ ] **步骤 4：运行相关测试**

运行：

```powershell
& D:\Python39\python.exe -m pytest tests\test_train_mpddf.py::test_compute_class_weights_from_training_subjects tests\test_train_mpddf.py::test_compute_class_weights_supports_power -q
```

预期结果：

```text
2 passed
```

---

### 任务 2：增加 Class Weight Power 命令行参数

**文件：**
- 修改：`train_mpddf.py`
- 修改：`tests/test_train_mpddf.py`

- [ ] **步骤 1：先写失败的参数解析测试**

加入：

```python
def test_parse_args_accepts_class_weight_power(monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        ["train_mpddf.py", "--class-weight-power", "0.5"],
    )

    args = train_mpddf._parse_args()

    assert args.class_weight_power == 0.5
```

- [ ] **步骤 2：运行测试，确认它失败**

运行：

```powershell
& D:\Python39\python.exe -m pytest tests\test_train_mpddf.py::test_parse_args_accepts_class_weight_power -q
```

预期结果：

```text
SystemExit: 2
```

- [ ] **步骤 3：增加 CLI 参数**

在 `train_mpddf.py` 的 `_parse_args()` 中加入：

```python
parser.add_argument(
    "--class-weight-power",
    type=float,
    default=0.5,
    help=(
        "Strength of inverse-frequency class weights. "
        "0 disables weighting, 0.5 softens weighting, 1.0 keeps full weighting."
    ),
)
```

- [ ] **步骤 4：传入并打印 power**

在 `main()` 中，将：

```python
class_weights = _compute_class_weights(train_subjects)
print(f"class_weights={class_weights.tolist()}")
```

替换为：

```python
class_weights = _compute_class_weights(
    train_subjects,
    power=args.class_weight_power,
)
print(f"class_weight_power={args.class_weight_power}")
print(f"class_weights={class_weights.tolist()}")
```

- [ ] **步骤 5：运行参数解析测试**

运行：

```powershell
& D:\Python39\python.exe -m pytest tests\test_train_mpddf.py::test_parse_args_accepts_class_weight_power -q
```

预期结果：

```text
1 passed
```

---

### 任务 3：增加概率收集辅助函数

**文件：**
- 修改：`train_mpddf.py`
- 修改：`tests/test_train_mpddf.py`

- [ ] **步骤 1：先写失败测试**

在 `tests/test_train_mpddf.py` 中加入这个小模型和测试：

```python
class OneInputProbModel(torch.nn.Module):
    def forward(self, x):
        return torch.log(torch.tensor(
            [
                [0.8, 0.2],
                [0.4, 0.6],
                [0.3, 0.7],
            ],
            dtype=torch.float32,
        ))


def test_collect_probabilities_returns_labels_and_fatigue_probs():
    x = torch.zeros(3, 1)
    labels = torch.tensor([0, 1, 1], dtype=torch.long)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x, labels),
        batch_size=2,
        shuffle=False,
    )

    y_true, y_probs = train_mpddf._collect_probabilities(OneInputProbModel(), loader)

    assert y_true.tolist() == [0, 1, 1]
    assert np.allclose(y_probs, [0.2, 0.6, 0.7])
```

- [ ] **步骤 2：运行测试，确认它失败**

运行：

```powershell
& D:\Python39\python.exe -m pytest tests\test_train_mpddf.py::test_collect_probabilities_returns_labels_and_fatigue_probs -q
```

预期结果：

```text
AttributeError: module 'train_mpddf' has no attribute '_collect_probabilities'
```

- [ ] **步骤 3：实现概率收集函数**

在 `train_mpddf.py` 中，将下面函数加到 `_evaluate_model` 上方：

```python
def _collect_probabilities(model, loader):
    y_true = []
    y_probs = []

    for batch in loader:
        *inputs, labels = batch
        probs = predict_modalities(model, *inputs).cpu().numpy()
        y_true.extend(labels.numpy().tolist())
        y_probs.extend(probs[:, 1].tolist())

    return np.asarray(y_true), np.asarray(y_probs)
```

- [ ] **步骤 4：运行测试**

运行：

```powershell
& D:\Python39\python.exe -m pytest tests\test_train_mpddf.py::test_collect_probabilities_returns_labels_and_fatigue_probs -q
```

预期结果：

```text
1 passed
```

---

### 任务 4：增加 Threshold Search

**文件：**
- 修改：`train_mpddf.py`
- 修改：`tests/test_train_mpddf.py`

- [ ] **步骤 1：先写验证最佳 fatigue F1 threshold 的失败测试**

加入：

```python
def test_search_best_threshold_optimizes_fatigue_f1():
    y_true = np.asarray([0, 0, 1, 1])
    y_probs = np.asarray([0.45, 0.55, 0.60, 0.90])
    thresholds = np.asarray([0.50, 0.65])

    threshold, metrics = train_mpddf._search_best_threshold(
        y_true,
        y_probs,
        thresholds=thresholds,
        metric_name="fatigue_f1",
    )

    assert threshold == 0.65
    assert metrics["fatigue_precision"] == 1.0
    assert metrics["fatigue_recall"] == 0.5
    assert metrics["fatigue_f1"] == pytest.approx(2 / 3)
```

确保 `tests/test_train_mpddf.py` 中导入了 `pytest`：

```python
import pytest
```

- [ ] **步骤 2：运行测试，确认它失败**

运行：

```powershell
& D:\Python39\python.exe -m pytest tests\test_train_mpddf.py::test_search_best_threshold_optimizes_fatigue_f1 -q
```

预期结果：

```text
AttributeError: module 'train_mpddf' has no attribute '_search_best_threshold'
```

- [ ] **步骤 3：实现 threshold helper**

在 `train_mpddf.py` 中，将下面代码加到 `_evaluate_model` 上方：

```python
def _predictions_from_threshold(y_probs, threshold):
    return (np.asarray(y_probs) >= threshold).astype(np.int64)


def _search_best_threshold(
    y_true,
    y_probs,
    thresholds=None,
    metric_name="fatigue_f1",
):
    thresholds = (
        np.asarray(thresholds, dtype=np.float32)
        if thresholds is not None
        else np.round(np.arange(0.10, 0.91, 0.01), 2)
    )
    best_threshold = 0.5
    best_metrics = None
    best_value = float("-inf")

    for threshold in thresholds:
        y_pred = _predictions_from_threshold(y_probs, float(threshold))
        metrics = evaluate_predictions(y_true, y_pred, y_probs)
        value = metrics.get(metric_name, float("-inf"))
        if np.isnan(value):
            continue
        if value > best_value:
            best_value = value
            best_threshold = float(threshold)
            best_metrics = metrics

    if best_metrics is None:
        y_pred = _predictions_from_threshold(y_probs, 0.5)
        best_metrics = evaluate_predictions(y_true, y_pred, y_probs)
    return best_threshold, best_metrics
```

- [ ] **步骤 4：运行测试**

运行：

```powershell
& D:\Python39\python.exe -m pytest tests\test_train_mpddf.py::test_search_best_threshold_optimizes_fatigue_f1 -q
```

预期结果：

```text
1 passed
```

---

### 任务 5：使用选出的 Threshold 评估测试集

**文件：**
- 修改：`train_mpddf.py`
- 修改：`tests/test_train_mpddf.py`

- [ ] **步骤 1：先写失败测试**

加入：

```python
def test_evaluate_probabilities_uses_threshold():
    y_true = np.asarray([0, 0, 1, 1])
    y_probs = np.asarray([0.45, 0.55, 0.60, 0.90])

    metrics = train_mpddf._evaluate_probabilities(y_true, y_probs, threshold=0.65)

    assert metrics["confusion_matrix"] == [[2, 0], [1, 1]]
    assert metrics["fatigue_precision"] == 1.0
    assert metrics["fatigue_recall"] == 0.5
```

- [ ] **步骤 2：运行测试，确认它失败**

运行：

```powershell
& D:\Python39\python.exe -m pytest tests\test_train_mpddf.py::test_evaluate_probabilities_uses_threshold -q
```

预期结果：

```text
AttributeError: module 'train_mpddf' has no attribute '_evaluate_probabilities'
```

- [ ] **步骤 3：实现 threshold 评估函数**

在 `train_mpddf.py` 中加入：

```python
def _evaluate_probabilities(y_true, y_probs, threshold):
    y_pred = _predictions_from_threshold(y_probs, threshold)
    return evaluate_predictions(y_true, y_pred, y_probs)
```

然后将 `_evaluate_model` 替换为：

```python
def _evaluate_model(model, test_loader, threshold=0.5):
    y_true, y_probs = _collect_probabilities(model, test_loader)
    return _evaluate_probabilities(y_true, y_probs, threshold=threshold)
```

- [ ] **步骤 4：运行测试**

运行：

```powershell
& D:\Python39\python.exe -m pytest tests\test_train_mpddf.py::test_evaluate_probabilities_uses_threshold -q
```

预期结果：

```text
1 passed
```

---

### 任务 6：把 Threshold Search 接入主训练流程

**文件：**
- 修改：`train_mpddf.py`

- [ ] **步骤 1：增加 threshold metric CLI 参数**

在 `_parse_args()` 中加入：

```python
parser.add_argument(
    "--threshold-metric",
    type=str,
    default="fatigue_f1",
    choices=["fatigue_f1", "balanced_accuracy", "pr_auc", "roc_auc"],
    help="Validation metric used to choose the fatigue decision threshold",
)
```

- [ ] **步骤 2：训练后在验证集搜索最佳 threshold**

在 `main()` 中，将：

```python
history = trainer.fit(train_loader, val_loader)
metrics = _evaluate_model(trainer.model, test_loader)
```

替换为：

```python
history = trainer.fit(train_loader, val_loader)

val_y_true, val_y_probs = _collect_probabilities(trainer.model, val_loader)
best_threshold, best_threshold_metrics = _search_best_threshold(
    val_y_true,
    val_y_probs,
    metric_name=args.threshold_metric,
)
print(f"threshold_metric={args.threshold_metric}")
print(f"best_threshold={best_threshold:.2f}")
print(
    "best_threshold_val_metrics="
    f"fatigue_precision={best_threshold_metrics['fatigue_precision']:.4f}, "
    f"fatigue_recall={best_threshold_metrics['fatigue_recall']:.4f}, "
    f"fatigue_f1={best_threshold_metrics['fatigue_f1']:.4f}, "
    f"balanced_accuracy={best_threshold_metrics['balanced_accuracy']:.4f}, "
    f"pr_auc={best_threshold_metrics['pr_auc']:.4f}, "
    f"roc_auc={best_threshold_metrics['roc_auc']:.4f}"
)

metrics = _evaluate_model(
    trainer.model,
    test_loader,
    threshold=best_threshold,
)
```

- [ ] **步骤 3：在最终测试输出里打印 threshold**

在 `print(f"test_accuracy=...")` 之前加入：

```python
print(f"test_threshold={best_threshold:.2f}")
```

- [ ] **步骤 4：运行相关测试**

运行：

```powershell
& D:\Python39\python.exe -m pytest tests\test_train_mpddf.py -q
```

预期结果：

```text
all tests pass
```

---

### 任务 7：完整验证

**文件：**
- 除非测试失败，否则不需要继续改代码。

- [ ] **步骤 1：运行完整测试集**

运行：

```powershell
& D:\Python39\python.exe -m pytest -q
```

预期结果：

```text
all tests pass
```

- [ ] **步骤 2：运行一个小规模 MPD-DF smoke training**

运行：

```powershell
& D:\Python39\python.exe d:\1dcnn\train_mpddf.py `
  --data-dir "D:\1dcnn\data\MPD-DF\preprocessed" `
  --epochs 1 `
  --batch-size 8 `
  --max-subjects 3 `
  --max-windows-per-subject 8 `
  --class-weight-power 0.5
```

预期日志包含：

```text
class_weight_power=0.5
class_weights=[...]
threshold_metric=fatigue_f1
best_threshold=...
test_threshold=...
Training complete
```

- [ ] **步骤 3：运行正式训练命令**

运行：

```powershell
& D:\Python39\python.exe d:\1dcnn\train_mpddf.py `
  --data-dir "D:\1dcnn\data\MPD-DF\preprocessed" `
  --epochs 40 `
  --batch-size 8 `
  --class-weight-power 0.5 `
  --threshold-metric fatigue_f1
```

预期变化：

```text
fatigue_recall 可能会低于之前的 0.7978
如果 threshold search 找到更保守的阈值，fatigue_precision 应该提升
fatigue_f1 是主要比较指标
roc_auc/pr_auc 仍然作为不受 threshold 影响的参考指标
```

---

## 自检

需求覆盖：
- 验证集 threshold search：任务 3、4、5、6 覆盖。
- class weight power：任务 1、2 覆盖。
- 训练命令兼容性：新 CLI 参数都有默认值，旧命令仍可运行。

占位内容检查：
- 没有 TBD 或 TODO 占位。
- 每个代码修改任务都给出了具体代码。
- 每个测试任务都给出了 pytest 命令和预期结果。

类型一致性：
- `_compute_class_weights(..., power=...)` 返回 `torch.Tensor`，匹配 `Trainer(class_weights=...)`。
- `_collect_probabilities()` 返回 NumPy 数组，匹配 `_search_best_threshold()` 和 `_evaluate_probabilities()`。
- `_evaluate_model(model, test_loader, threshold=...)` 仍然是主脚本中的单一评估入口。
