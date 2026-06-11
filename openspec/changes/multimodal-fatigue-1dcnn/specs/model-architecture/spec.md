## ADDED Requirements

### Requirement: SignalEncoder module
The system SHALL provide a `SignalEncoder` class that encodes single-modal physiological signals using 1D-CNN with the following layer sequence:
Conv1d(in_channels, 32, kernel_size=7, padding=3) → BatchNorm1d(32) → ReLU → MaxPool1d(2) →
Conv1d(32, 64, kernel_size=5, padding=2) → BatchNorm1d(64) → ReLU → MaxPool1d(2) →
Conv1d(64, out_dim, kernel_size=3, padding=1) → BatchNorm1d(out_dim) → ReLU → AdaptiveAvgPool1d(1).

#### Scenario: EEG encoding
- **WHEN** a tensor of shape [B, 32, 2000] is passed to SignalEncoder(in_channels=32, out_dim=128)
- **THEN** the output SHALL be a tensor of shape [B, 128]

#### Scenario: ECG encoding
- **WHEN** a tensor of shape [B, 1, 2000] is passed to SignalEncoder(in_channels=1, out_dim=64)
- **THEN** the output SHALL be a tensor of shape [B, 64]

#### Scenario: Configurable channel count
- **WHEN** SignalEncoder is instantiated with in_channels=8
- **THEN** the first Conv1d layer SHALL accept 8 input channels

### Requirement: MultimodalFatigueNet fusion
The system SHALL provide a `MultimodalFatigueNet` class that accepts EEG, ECG, and Resp tensors, encodes each via a dedicated SignalEncoder, concatenates their output features, and classifies via a 3-layer MLP with Dropout.

#### Scenario: Three-modal forward pass
- **WHEN** inputs (eeg=[B,32,T], ecg=[B,1,T], resp=[B,1,T]) are passed to MultimodalFatigueNet with default config
- **THEN** the output SHALL be a tensor of shape [B, num_classes]

#### Scenario: Binary classification
- **WHEN** MultimodalFatigueNet is instantiated with num_classes=2
- **THEN** the output SHALL contain 2 logits per sample

#### Scenario: Multi-class classification
- **WHEN** MultimodalFatigueNet is instantiated with num_classes=3
- **THEN** the output SHALL contain 3 logits per sample

### Requirement: No in-place mutation in forward pass
All forward methods SHALL create new tensors rather than mutating input tensors, following the immutability principle.

#### Scenario: Input preservation
- **WHEN** an input tensor is passed through any model forward method
- **THEN** the original input tensor SHALL remain unchanged after the forward call
