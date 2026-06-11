## ADDED Requirements

### Requirement: Bandpass filtering
The system SHALL provide a bandpass filter function using scipy's Butterworth filter that accepts lowcut, highcut, sampling frequency, and filter order as parameters.

#### Scenario: EEG bandpass
- **WHEN** bandpass_filter(signal, lowcut=1, highcut=45, fs=250, order=4) is called on raw EEG data
- **THEN** the output SHALL contain only frequency components between 1 Hz and 45 Hz

#### Scenario: ECG bandpass
- **WHEN** bandpass_filter(signal, lowcut=0.5, highcut=40, fs=250, order=4) is called on raw ECG data
- **THEN** the output SHALL contain only frequency components between 0.5 Hz and 40 Hz

### Requirement: Notch filter
The system SHALL provide a notch filter function to remove power line interference at a specified frequency.

#### Scenario: 50 Hz notch
- **WHEN** notch_filter(signal, freq=50, fs=250) is called
- **THEN** the output SHALL have 50 Hz component attenuated by at least 30 dB

### Requirement: Z-score normalization
The system SHALL provide per-channel z-score normalization: (x - mean) / std, computed independently for each channel.

#### Scenario: Multi-channel normalization
- **WHEN** zscore_normalize(signal) is called on a [channels, time] array
- **THEN** each channel SHALL have mean ≈ 0 and std ≈ 1 after normalization
- **THEN** the input array SHALL NOT be mutated

### Requirement: Sliding window segmentation
The system SHALL provide a function that segments continuous multi-channel signals into overlapping windows with configurable window length and step size.

#### Scenario: Default windowing
- **WHEN** segment_windows(data, window_sec=8, step_sec=2, fs=250) is called on a [channels, total_samples] array
- **THEN** each window SHALL contain window_sec * fs = 2000 samples per channel
- **THEN** consecutive windows SHALL overlap by (window_sec - step_sec) * fs = 1500 samples

#### Scenario: Output shape
- **WHEN** segment_windows is called with data of shape [C, T_total]
- **THEN** the output SHALL be of shape [N_windows, C, window_samples] where N_windows = floor((T_total - window_samples) / step_samples) + 1
