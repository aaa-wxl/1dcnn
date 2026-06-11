## ADDED Requirements

### Requirement: Training loop
The system SHALL provide a Trainer class that executes the standard PyTorch training loop: forward pass → loss computation → backward pass → optimizer step, for a configurable number of epochs.

#### Scenario: Single training step
- **WHEN** trainer.train_epoch() processes one batch of (eeg, ecg, resp, labels)
- **THEN** the model parameters SHALL be updated (gradients applied)
- **THEN** the loss value for that batch SHALL be returned

#### Scenario: Validation step
- **WHEN** trainer.validate() runs on the validation set
- **THEN** model SHALL be in eval mode (no gradients)
- **THEN** average validation loss and accuracy SHALL be returned

### Requirement: Early stopping
The system SHALL stop training when validation loss does not improve for a configurable number of epochs (patience).

#### Scenario: Early stop triggered
- **WHEN** val_loss does not decrease for patience=10 consecutive epochs
- **THEN** training SHALL terminate
- **THEN** the best model weights SHALL be restored

#### Scenario: No early stop
- **WHEN** val_loss improves at least once within patience epochs
- **THEN** training SHALL continue to max_epochs

### Requirement: Checkpoint saving
The system SHALL save model checkpoints when validation loss reaches a new minimum, including model state_dict, optimizer state, epoch number, and best val_loss.

#### Scenario: Best model saved
- **WHEN** val_loss reaches a new minimum during training
- **THEN** a checkpoint file SHALL be written to the configured checkpoint directory
- **THEN** the checkpoint SHALL contain model_state_dict, optimizer_state_dict, epoch, best_val_loss

### Requirement: Learning rate scheduling
The system SHALL support ReduceLROnPlateau scheduler that reduces learning rate by a factor when validation loss plateaus.

#### Scenario: LR reduction
- **WHEN** val_loss does not improve for scheduler patience=5 epochs
- **THEN** learning rate SHALL be multiplied by factor=0.5
