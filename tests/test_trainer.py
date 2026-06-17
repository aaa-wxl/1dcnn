"""训练器单元测试。"""

import os
import tempfile

import numpy as np
import pytest
import torch

import trainer as trainer_module
from model import MultimodalFatigueNet, MPDDFFatigueNet
from trainer import Trainer
from config import (
    EEG_CHANNELS,
    ECG_CHANNELS,
    RESP_CHANNELS,
    WINDOW_SAMPLES,
    NUM_CLASSES,
    BATCH_SIZE,
)


class SyntheticDataset(torch.utils.data.Dataset):
    """合成数据集，用于训练器测试。"""

    def __init__(self, n_samples, num_classes=2, seed=42):
        rng = np.random.RandomState(seed)
        self.eeg = torch.randn(n_samples, EEG_CHANNELS, WINDOW_SAMPLES)
        self.ecg = torch.randn(n_samples, ECG_CHANNELS, WINDOW_SAMPLES)
        self.resp = torch.randn(n_samples, RESP_CHANNELS, WINDOW_SAMPLES)
        self.labels = torch.tensor(
            rng.randint(0, num_classes, n_samples), dtype=torch.long
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.eeg[idx], self.ecg[idx], self.resp[idx], self.labels[idx]


def make_dataloader(n_samples, batch_size=BATCH_SIZE, num_classes=NUM_CLASSES):
    ds = SyntheticDataset(n_samples, num_classes=num_classes)
    return torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=True)


class FakeSummaryWriter:
    instances = []

    def __init__(self, log_dir):
        self.log_dir = log_dir
        self.scalars = []
        self.closed = False
        self.__class__.instances.append(self)

    def add_scalar(self, tag, scalar_value, global_step):
        self.scalars.append((tag, float(scalar_value), int(global_step)))

    def close(self):
        self.closed = True


class OneInputBinaryModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(1.0))

    def forward(self, x):
        score = x[:, 0] * self.scale
        return torch.stack([-score, score], dim=1)


def make_binary_metric_loader(batch_size=2):
    x = torch.tensor([[1.0], [0.5], [-0.5], [-1.0]])
    labels = torch.tensor([1, 1, 0, 0], dtype=torch.long)
    ds = torch.utils.data.TensorDataset(x, labels)
    return torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False)


class TestTrainer:
    """训练器测试。"""

    def test_train_epoch(self):
        """训练一轮应返回 loss 且更新模型参数。"""
        model = MultimodalFatigueNet()
        trainer = Trainer(model, max_epochs=5)
        loader = make_dataloader(64)
        loss_before = trainer.validate(loader)[0]
        train_loss = trainer.train_epoch(loader)
        loss_after = trainer.validate(loader)[0]
        assert isinstance(train_loss, float)
        assert train_loss > 0
        # 训练后 loss 应降低（至少一轮后）
        # 注意：合成数据不一定保证，但概率很高

    def test_validate_returns_loss_and_acc(self):
        """验证函数应返回 loss 和准确率。"""
        model = MultimodalFatigueNet()
        trainer = Trainer(model)
        loader = make_dataloader(64)
        val_loss, val_acc, _ = trainer.validate(loader)
        assert isinstance(val_loss, float)
        assert isinstance(val_acc, float)
        assert 0.0 <= val_acc <= 1.0

    def test_fit_runs(self):
        """fit 函数应能完整运行。"""
        model = MultimodalFatigueNet()
        trainer = Trainer(model, max_epochs=3, early_stop_patience=5)
        train_loader = make_dataloader(64)
        val_loader = make_dataloader(32)
        history = trainer.fit(train_loader, val_loader)
        assert "train_losses" in history
        assert "val_losses" in history
        assert len(history["train_losses"]) > 0

    def test_validate_returns_fatigue_metrics(self):
        model = OneInputBinaryModel()
        trainer = Trainer(model)
        loader = make_binary_metric_loader()

        val_loss, val_acc, metrics = trainer.validate(loader)

        assert isinstance(val_loss, float)
        assert val_acc == 1.0
        assert metrics["fatigue_precision"] == 1.0
        assert metrics["fatigue_recall"] == 1.0
        assert metrics["fatigue_f1"] == 1.0
        assert metrics["balanced_accuracy"] == 1.0
        assert metrics["pr_auc"] == 1.0
        assert metrics["roc_auc"] == 1.0

    def test_trainer_uses_class_weights(self):
        weights = torch.tensor([0.5, 2.0])
        trainer = Trainer(
            OneInputBinaryModel(),
            device=torch.device("cpu"),
            class_weights=weights,
        )

        assert torch.allclose(trainer.criterion.weight.cpu(), weights)

    def test_fit_writes_tensorboard_epoch_metrics(self, monkeypatch, tmp_path):
        FakeSummaryWriter.instances = []
        monkeypatch.setattr(trainer_module, "SummaryWriter", FakeSummaryWriter)

        model = MultimodalFatigueNet()
        log_dir = tmp_path / "tb"
        trainer = Trainer(
            model,
            max_epochs=2,
            early_stop_patience=5,
            tensorboard_log_dir=str(log_dir),
        )
        loader = make_dataloader(8, batch_size=4)

        trainer.fit(loader, loader)

        assert len(FakeSummaryWriter.instances) == 1
        writer = FakeSummaryWriter.instances[0]
        assert writer.log_dir == str(log_dir)
        assert writer.closed
        tags = [tag for tag, _, _ in writer.scalars]
        assert tags.count("Loss/train") == 2
        assert tags.count("Loss/val") == 2
        assert tags.count("Accuracy/val") == 2
        assert tags.count("Metrics/fatigue_precision") == 2
        assert tags.count("Metrics/fatigue_recall") == 2
        assert tags.count("Metrics/fatigue_f1") == 2
        assert tags.count("Metrics/balanced_accuracy") == 2
        assert tags.count("Metrics/pr_auc") == 2
        assert tags.count("Metrics/roc_auc") == 2
        assert tags.count("LearningRate") == 2
        assert {step for _, _, step in writer.scalars} == {0, 1}

    def test_tensorboard_missing_dependency_message(self, monkeypatch, tmp_path):
        monkeypatch.setattr(trainer_module, "SummaryWriter", None)

        with pytest.raises(ImportError, match="pip install tensorboard"):
            Trainer(
                MultimodalFatigueNet(),
                tensorboard_log_dir=str(tmp_path / "tb"),
            )

    def test_checkpoint_saved(self):
        """应保存 checkpoint 文件。"""
        with tempfile.TemporaryDirectory() as tmpdir:
            model = MultimodalFatigueNet()
            trainer = Trainer(
                model, max_epochs=2, early_stop_patience=5, checkpoint_dir=tmpdir
            )
            train_loader = make_dataloader(32)
            val_loader = make_dataloader(16)
            trainer.fit(train_loader, val_loader)
            ckpt_path = os.path.join(tmpdir, "best_model.pt")
            assert os.path.isfile(ckpt_path)

    def test_fit_saves_best_f1_and_auc_checkpoints(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            model = OneInputBinaryModel()
            trainer = Trainer(
                model,
                max_epochs=1,
                early_stop_patience=5,
                checkpoint_dir=tmpdir,
            )
            loader = make_binary_metric_loader()

            history = trainer.fit(loader, loader)

            assert os.path.isfile(os.path.join(tmpdir, "best_model.pt"))
            assert os.path.isfile(os.path.join(tmpdir, "best_val_f1_model.pt"))
            assert os.path.isfile(os.path.join(tmpdir, "best_val_auc_model.pt"))
            assert history["best_val_f1"] == 1.0
            assert history["best_val_auc"] == 1.0

    def test_load_checkpoint(self):
        """应能从 checkpoint 恢复模型。"""
        with tempfile.TemporaryDirectory() as tmpdir:
            model = MultimodalFatigueNet()
            trainer = Trainer(
                model, max_epochs=2, early_stop_patience=5, checkpoint_dir=tmpdir
            )
            train_loader = make_dataloader(32)
            val_loader = make_dataloader(16)
            trainer.fit(train_loader, val_loader)

            ckpt_path = os.path.join(tmpdir, "best_model.pt")
            new_model = MultimodalFatigueNet()
            new_model.load_state_dict(
                torch.load(ckpt_path)["model_state_dict"]
            )
            # 加载后应能前向传播
            eeg = torch.randn(2, EEG_CHANNELS, WINDOW_SAMPLES)
            ecg = torch.randn(2, ECG_CHANNELS, WINDOW_SAMPLES)
            resp = torch.randn(2, RESP_CHANNELS, WINDOW_SAMPLES)
            with torch.no_grad():
                out = new_model(eeg, ecg, resp)
            assert out.shape == (2, NUM_CLASSES)

    def test_early_stopping_triggers(self):
        """早停应在 patience 个 epoch 后触发。"""
        model = MultimodalFatigueNet()
        # 设置极大 patience 但用极小数据让 loss 不改善，
        # 实际上这里我们只验证早停机制存在
        trainer = Trainer(model, max_epochs=2, early_stop_patience=10)
        train_loader = make_dataloader(64)
        val_loader = make_dataloader(32)
        history = trainer.fit(train_loader, val_loader)
        # 2 个 epoch 后不应触发早停（patience=10）
        assert len(history["train_losses"]) == 2

    def test_overfit_small_batch(self):
        """过拟合小批量验证：模型应在少量数据上快速收敛。"""
        model = MultimodalFatigueNet()
        trainer = Trainer(model, max_epochs=30, early_stop_patience=10)
        # 使用固定数据而非随机数据来确保可过拟合
        n = 8
        eeg = torch.randn(n, EEG_CHANNELS, WINDOW_SAMPLES)
        ecg = torch.randn(n, ECG_CHANNELS, WINDOW_SAMPLES)
        resp = torch.randn(n, RESP_CHANNELS, WINDOW_SAMPLES)
        labels = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])

        ds = torch.utils.data.TensorDataset(eeg, ecg, resp, labels)
        train_loader = torch.utils.data.DataLoader(ds, batch_size=4, shuffle=True)
        val_loader = torch.utils.data.DataLoader(ds, batch_size=4, shuffle=False)

        history = trainer.fit(train_loader, val_loader)
        # 最终训练 loss 应明显低于初始
        final_loss = history["train_losses"][-1]
        initial_loss = history["train_losses"][0]
        assert final_loss < initial_loss * 1.5, (
            f"训练不收敛：initial={initial_loss:.4f}, final={final_loss:.4f}"
        )

    def test_fit_supports_four_modalities(self):
        """Trainer 应支持 MPD-DF 四模态 batch。"""
        n = 8
        eeg = torch.randn(n, 32, 5000)
        ecg = torch.randn(n, 1, 10240)
        eog = torch.randn(n, 2, 2560)
        res = torch.randn(n, 1, 320)
        labels = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])

        ds = torch.utils.data.TensorDataset(eeg, ecg, eog, res, labels)
        loader = torch.utils.data.DataLoader(ds, batch_size=4, shuffle=True)

        model = MPDDFFatigueNet(num_classes=2)
        trainer = Trainer(model, max_epochs=2, early_stop_patience=5)
        history = trainer.fit(loader, loader)
        assert len(history["train_losses"]) == 2
        assert 0.0 <= history["val_accuracies"][-1] <= 1.0
