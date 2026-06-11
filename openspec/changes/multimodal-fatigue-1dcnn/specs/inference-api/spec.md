## ADDED Requirements

### Requirement: Model loading
The system SHALL provide a function to load a trained MultimodalFatigueNet from a checkpoint file, restoring model weights and configuration.

#### Scenario: Load from checkpoint
- **WHEN** load_model(checkpoint_path) is called with a valid checkpoint path
- **THEN** a MultimodalFatigueNet instance SHALL be returned with weights loaded from the checkpoint
- **THEN** the model SHALL be in eval mode

#### Scenario: Missing checkpoint
- **WHEN** load_model is called with a non-existent path
- **THEN** a FileNotFoundError SHALL be raised with a descriptive message

### Requirement: Fatigue probability prediction
The system SHALL provide a predict function that accepts preprocessed EEG/ECG/Resp windows and returns fatigue class probabilities.

#### Scenario: Binary prediction
- **WHEN** predict(model, eeg, ecg, resp) is called with batch tensors
- **THEN** the output SHALL be a tensor of shape [B, num_classes] with softmax probabilities

#### Scenario: Single sample prediction
- **WHEN** predict_single(model, eeg, ecg, resp) is called with single-sample tensors of shape [1, C, T]
- **THEN** a dictionary SHALL be returned with keys "fatigue_prob" (float) and "predicted_class" (int)

### Requirement: Batch prediction
The system SHALL support batched inference on multiple windows simultaneously.

#### Scenario: Batch inference
- **WHEN** predict_batch(model, eeg, ecg, resp) is called with batch tensors [N, C, T]
- **THEN** the output SHALL be a list of N dictionaries, each with "fatigue_prob" and "predicted_class"
