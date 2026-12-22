from pathlib import Path

import librosa
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

MANIFEST_PATH = Path("data/processed/manifest_clean.csv")
OUTPUT_PATH = Path("data/processed/features.csv")

# Shared 16 kHz DSP settings (aligned with src/signal_analysis.py)
SAMPLE_RATE = 16000
N_FFT = 1024               # 64 ms window, 15.625 Hz frequency bin spacing
HOP_LENGTH = 160           # 10 ms frame step (shared across all features)
RMS_FRAME_LENGTH = 512     # 32 ms RMS energy and ZCR window
HIGHPASS_HZ = 400          # Suppress DC offset, hum, and <400 Hz room/mic rumble
F_MIN_HZ = 500
F_MAX_HZ = 4000
N_MELS = 40                # Mel filters concentrated inside [400, 4000] Hz
N_MFCC = 13
SPAN_PAD_SEC = 0.04        # 40 ms context padding around active whistle span
ACTIVE_RMS_RATIO = 0.12    # 12% of peak RMS marks active whistle frames
MIN_BURST_SEC = 0.05       # Reject clicks shorter than 50 ms
MIN_GAP_SEC = 0.07         # Bridge brief mid-burst dips shorter than 70 ms
MIN_SLOPE_FRAMES = 5       # Require >= 50 ms voiced run for pitch slope fit
EPS = 1e-12

HIGHPASS_SOS = butter(4, HIGHPASS_HZ, btype="highpass", fs=SAMPLE_RATE, output="sos")


def find_true_runs(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return start and exclusive end indices of contiguous True segments."""
    padded = np.concatenate(([False], mask.astype(bool), [False]))
    transitions = np.diff(padded.astype(int))
    return np.where(transitions == 1)[0], np.where(transitions == -1)[0]


def remove_dc_and_highpass(raw_signal: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Remove DC offset and apply a zero-phase 4th-order Butterworth high-pass filter."""
    centered = raw_signal.astype(np.float64) - float(np.mean(raw_signal))
    if len(centered) <= 15:
        return centered.astype(np.float32)
    sos = (
        HIGHPASS_SOS
        if sample_rate == SAMPLE_RATE
        else butter(4, HIGHPASS_HZ, btype="highpass", fs=sample_rate, output="sos")
    )
    return sosfiltfilt(sos, centered).astype(np.float32)


def detect_burst_segments(active_mask: np.ndarray, hop_sec: float) -> list[list[int]]:
    """Return merged [start_frame, end_frame] burst spans after click/dip filtering."""
    starts, ends = find_true_runs(active_mask)
    segments = [
        [int(start_idx), int(end_idx)]
        for start_idx, end_idx in zip(starts, ends)
        if (end_idx - start_idx) * hop_sec >= MIN_BURST_SEC
    ]
    if not segments:
        return []
    merged = [segments[0]]
    for start_idx, end_idx in segments[1:]:
        if (start_idx - merged[-1][1]) * hop_sec < MIN_GAP_SEC:
            merged[-1][1] = end_idx
        else:
            merged.append([start_idx, end_idx])
    return merged


def compute_within_burst_slope(
    times_sec: np.ndarray,
    values: np.ndarray,
    valid_mask: np.ndarray,
) -> float:
    """Duration-weighted mean linear slope across contiguous valid runs."""
    starts, ends = find_true_runs(valid_mask)
    weighted_sum, total_frames = 0.0, 0
    for start_idx, end_idx in zip(starts, ends):
        run_len = end_idx - start_idx
        if run_len < MIN_SLOPE_FRAMES:
            continue
        seg_t = times_sec[start_idx:end_idx] - times_sec[start_idx]
        weighted_sum += float(np.polyfit(seg_t, values[start_idx:end_idx], 1)[0]) * run_len
        total_frames += run_len
    return weighted_sum / total_frames if total_frames > 0 else 0.0


def safe_delta(mfcc_matrix: np.ndarray, order: int) -> np.ndarray:
    """Compute MFCC delta safely even on very short clips."""
    n_frames = mfcc_matrix.shape[1]
    width = min(9, n_frames if n_frames % 2 == 1 else n_frames - 1)
    min_width = 3 if order == 1 else 5
    if width < min_width:
        return np.zeros_like(mfcc_matrix)
    return librosa.feature.delta(mfcc_matrix, width=width, order=order)


def extract_features_from_signal(
    raw_signal: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
) -> dict[str, float] | None:
    """Extract D=107 whistle features from a mono signal; returns None if silent/empty."""
    if raw_signal.size < RMS_FRAME_LENGTH:
        return None

    hop_sec = HOP_LENGTH / sample_rate
    filtered = remove_dc_and_highpass(raw_signal, sample_rate)
    peak_abs = float(np.max(np.abs(filtered)))
    if peak_abs < 1e-6:
        return None

    # Peak-normalize to remove microphone gain and distance differences across users
    normalized = filtered / (peak_abs + EPS)
    full_rms = librosa.feature.rms(y=normalized, frame_length=RMS_FRAME_LENGTH, hop_length=HOP_LENGTH)[0]
    max_rms = float(np.max(full_rms))
    if max_rms < 1e-6:
        return None

    raw_active = full_rms > ACTIVE_RMS_RATIO * max_rms
    initial_bursts = detect_burst_segments(raw_active, hop_sec)
    if not initial_bursts:
        starts, ends = find_true_runs(raw_active)
        if len(starts) == 0:
            return None
        initial_bursts = [[int(starts[0]), int(ends[-1])]]

    # Crop to active whistle span (+ small padding) to drop leading/trailing dead air
    pad_samples = int(round(SPAN_PAD_SEC * sample_rate))
    span_start_sample = max(0, initial_bursts[0][0] * HOP_LENGTH - pad_samples)
    span_end_sample = min(len(normalized), initial_bursts[-1][1] * HOP_LENGTH + pad_samples)
    span_signal = normalized[span_start_sample:span_end_sample]
    if span_signal.size < N_FFT:
        span_signal = normalized

    # Compute aligned 10 ms frame features from one shared STFT grid
    rms = librosa.feature.rms(y=span_signal, frame_length=RMS_FRAME_LENGTH, hop_length=HOP_LENGTH)[0]
    zcr = librosa.feature.zero_crossing_rate(y=span_signal, frame_length=RMS_FRAME_LENGTH, hop_length=HOP_LENGTH)[0]
    stft_mag = np.abs(librosa.stft(span_signal, n_fft=N_FFT, hop_length=HOP_LENGTH))
    freqs_hz = np.fft.rfftfreq(N_FFT, 1.0 / sample_rate)

    centroid = librosa.feature.spectral_centroid(S=stft_mag, sr=sample_rate)[0]
    bandwidth = librosa.feature.spectral_bandwidth(S=stft_mag, sr=sample_rate)[0]
    rolloff = librosa.feature.spectral_rolloff(S=stft_mag, sr=sample_rate, roll_percent=0.85)[0]
    flatness = librosa.feature.spectral_flatness(S=stft_mag)[0]

    mel_power = librosa.feature.melspectrogram(
        S=stft_mag ** 2, sr=sample_rate, n_mels=N_MELS, fmin=HIGHPASS_HZ, fmax=F_MAX_HZ
    )
    mel_db = librosa.power_to_db(mel_power, ref=max(float(np.max(mel_power)), EPS), top_db=80.0)
    mfcc = librosa.feature.mfcc(S=mel_db, n_mfcc=N_MFCC)
    mfcc_delta = safe_delta(mfcc, order=1)
    mfcc_delta2 = safe_delta(mfcc, order=2)

    n_frames = min(len(rms), len(zcr), len(centroid), mfcc.shape[1])
    rms = rms[:n_frames]
    zcr = zcr[:n_frames]
    centroid = centroid[:n_frames]
    bandwidth = bandwidth[:n_frames]
    rolloff = rolloff[:n_frames]
    flatness = flatness[:n_frames]
    mfcc = mfcc[:, :n_frames]
    mfcc_delta = mfcc_delta[:, :n_frames]
    mfcc_delta2 = mfcc_delta2[:, :n_frames]
    stft_mag = stft_mag[:, :n_frames]

    span_active = rms > ACTIVE_RMS_RATIO * (float(np.max(rms)) + EPS)
    span_bursts = detect_burst_segments(span_active, hop_sec)
    if not span_bursts:
        starts, ends = find_true_runs(span_active)
        if len(starts) == 0:
            return None
        span_bursts = [[int(starts[0]), int(ends[-1])]]

    # Mask valid burst frames only (excludes internal pauses and short clicks)
    burst_mask = np.zeros(n_frames, dtype=bool)
    sample_mask = np.zeros(len(span_signal), dtype=bool)
    for start_idx, end_idx in span_bursts:
        clipped_end = min(end_idx, n_frames)
        burst_mask[start_idx:clipped_end] = True
        sample_mask[max(0, start_idx * HOP_LENGTH):min(len(span_signal), clipped_end * HOP_LENGTH)] = True
    if not np.any(burst_mask):
        return None

    # 1) Temporal & burst-order features (15 features)
    burst_durs = np.array(
        [(min(end_idx, n_frames) - start_idx) * hop_sec for start_idx, end_idx in span_bursts],
        dtype=float,
    )
    active_dur_sec = float(np.sum(burst_durs))
    first_frame, last_frame = span_bursts[0][0], min(span_bursts[-1][1], n_frames)
    span_dur_sec = max(hop_sec, (last_frame - first_frame) * hop_sec)
    dur_ratios = burst_durs / (active_dur_sec + EPS)

    pauses_sec = [
        max(0.0, (span_bursts[idx][0] - span_bursts[idx - 1][1]) * hop_sec)
        for idx in range(1, len(span_bursts))
    ]
    span_energy = rms[first_frame:last_frame] ** 2
    total_energy = float(np.sum(span_energy)) + EPS
    norm_positions = np.linspace(0.0, 1.0, len(span_energy))
    energy_center_pos = float(np.sum(norm_positions * span_energy) / total_energy)
    energy_thirds = [float(np.sum(chunk) / total_energy) for chunk in np.array_split(span_energy, 3)]

    features: dict[str, float] = {
        "active_duration_sec": active_dur_sec,
        "span_duration_sec": float(span_dur_sec),
        "active_span_ratio": active_dur_sec / (span_dur_sec + EPS),
        "burst_count": float(len(span_bursts)),
        "burst_mean_dur_sec": float(np.mean(burst_durs)),
        "burst_dur_cv": float(np.std(burst_durs) / (np.mean(burst_durs) + EPS)) if len(burst_durs) > 1 else 0.0,
        "burst_1_dur_ratio": float(dur_ratios[0]),
        "burst_2_dur_ratio": float(dur_ratios[1]) if len(dur_ratios) > 1 else 0.0,
        "burst_3_dur_ratio": float(dur_ratios[2]) if len(dur_ratios) > 2 else 0.0,
        "burst_dur_diff_first_last": float(dur_ratios[0] - dur_ratios[-1]),
        "longest_pause_sec": float(max(pauses_sec)) if pauses_sec else 0.0,
        "energy_center_pos": energy_center_pos,
        "span_energy_t1": energy_thirds[0],
        "span_energy_t2": energy_thirds[1],
        "span_energy_t3": energy_thirds[2],
    }

    # 2) RMS energy & amplitude statistics on normalized active audio (5 features)
    active_rms = rms[burst_mask]
    active_samples = span_signal[sample_mask] if np.any(sample_mask) else span_signal
    active_sample_rms = float(np.sqrt(np.mean(active_samples ** 2)) + EPS)
    features.update({
        "rms_mean": float(np.mean(active_rms)),
        "rms_std": float(np.std(active_rms)),
        "rms_p90": float(np.percentile(active_rms, 90)),
        "amp_abs_mean": float(np.mean(np.abs(active_samples))),
        "crest_factor": float(np.max(np.abs(active_samples)) / active_sample_rms),
    })

    # 3) Zero-crossing rate on active frames (2 features)
    active_zcr = zcr[burst_mask]
    features.update({
        "zcr_mean": float(np.mean(active_zcr)),
        "zcr_std": float(np.std(active_zcr)),
    })

    # 4) Spectral descriptors on active STFT frames (8 features)
    for name, arr in (
        ("spectral_centroid", centroid),
        ("spectral_bandwidth", bandwidth),
        ("spectral_rolloff", rolloff),
        ("spectral_flatness", flatness),
    ):
        active_arr = arr[burst_mask]
        features[f"{name}_mean"] = float(np.mean(active_arr))
        features[f"{name}_std"] = float(np.std(active_arr))

    # 5) Fundamental pitch (pYIN) & speaker-normalized semitone trajectory (12 features)
    f0_hz, voiced_flags, _ = librosa.pyin(
        span_signal, fmin=F_MIN_HZ, fmax=F_MAX_HZ, sr=sample_rate, frame_length=N_FFT, hop_length=HOP_LENGTH
    )
    frame_times = librosa.times_like(rms, sr=sample_rate, hop_length=HOP_LENGTH)
    f0_len = min(len(f0_hz), len(voiced_flags), n_frames)
    voiced_mask = (
        voiced_flags[:f0_len]
        & burst_mask[:f0_len]
        & np.isfinite(f0_hz[:f0_len])
        & (f0_hz[:f0_len] > 0)
    )
    voiced_active_ratio = float(np.sum(voiced_mask)) / (float(np.sum(burst_mask[:f0_len])) + EPS)

    if np.any(voiced_mask):
        f0_series = f0_hz[:f0_len]
        valid_f0 = f0_series[voiced_mask]
        slope_mask = voiced_mask
        slope_times = frame_times[:f0_len]
    else:
        # Fallback: dominant active STFT peak inside [F_MIN_HZ, F_MAX_HZ]
        band_mask = (freqs_hz >= F_MIN_HZ) & (freqs_hz <= F_MAX_HZ)
        band_freqs = freqs_hz[band_mask]
        f0_series = band_freqs[np.argmax(stft_mag[band_mask, :], axis=0)]
        valid_f0 = f0_series[burst_mask]
        slope_mask = burst_mask
        slope_times = frame_times

    f0_median = float(np.median(valid_f0))
    f0_min = float(np.min(valid_f0))
    f0_max = float(np.max(valid_f0))
    f0_safe = np.where(np.isfinite(f0_series) & (f0_series > 0), f0_series, f0_median)
    f0_semitones = 12.0 * np.log2(f0_safe / (f0_median + EPS))
    valid_st = f0_semitones[slope_mask]
    st_thirds = [
        float(np.median(chunk)) if len(chunk) else 0.0
        for chunk in np.array_split(valid_st, 3)
    ]

    features.update({
        "f0_min_hz": f0_min,
        "f0_max_hz": f0_max,
        "f0_mean_hz": float(np.mean(valid_f0)),
        "f0_median_hz": f0_median,
        "f0_var_hz2": float(np.var(valid_f0)),
        "voiced_active_ratio": voiced_active_ratio,
        "f0_range_semitones": float(12.0 * np.log2((f0_max + EPS) / (f0_min + EPS))),
        "f0_within_burst_slope_hz_s": compute_within_burst_slope(slope_times, f0_safe, slope_mask),
        "f0_within_burst_slope_st_s": compute_within_burst_slope(slope_times, f0_semitones, slope_mask),
        "f0_rel_t1_st": st_thirds[0],
        "f0_rel_t2_st": st_thirds[1],
        "f0_rel_t3_st": st_thirds[2],
    })

    # 6) Whistle-band MFCC static + delta + delta2 summaries on active frames (65 features)
    for idx in range(N_MFCC):
        features[f"mfcc_{idx + 1}_mean"] = float(np.mean(mfcc[idx, burst_mask]))
        features[f"mfcc_{idx + 1}_std"] = float(np.std(mfcc[idx, burst_mask]))
        features[f"mfcc_delta_{idx + 1}_mean"] = float(np.mean(mfcc_delta[idx, burst_mask]))
        features[f"mfcc_delta_{idx + 1}_std"] = float(np.std(mfcc_delta[idx, burst_mask]))
        features[f"mfcc_delta2_{idx + 1}_std"] = float(np.std(mfcc_delta2[idx, burst_mask]))

    return features


def main() -> None:
    manifest_df = pd.read_csv(MANIFEST_PATH)
    rows = []
    errors = []

    for row_idx, row in manifest_df.iterrows():
        file_path = str(row["file_path"])
        try:
            raw_signal, sample_rate = librosa.load(file_path, sr=SAMPLE_RATE, mono=True)
            feat = extract_features_from_signal(raw_signal, sample_rate)
            if feat is None:
                raise ValueError("Empty, too short, or silent signal after filtering")

            record = {
                "file_path": file_path,
                "participant_id": str(row["participant_id"]),
                "command_norm": str(row["command_norm"]),
                "folder_class": str(row["folder_class"]),
            }
            record.update(feat)
            rows.append(record)
        except Exception as err:
            errors.append((file_path, str(err)))

        if (row_idx + 1) % 200 == 0 or (row_idx + 1) == len(manifest_df):
            print(f"Processed {row_idx + 1}/{len(manifest_df)} files...")

    feat_df = pd.DataFrame(rows)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    feat_df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")

    numeric_df = feat_df.select_dtypes(include=[np.number])
    nan_inf_count = int(
        numeric_df.isin([np.inf, -np.inf]).sum().sum() + numeric_df.isna().sum().sum()
    )
    print(f"Extracted rows: {len(feat_df)}")
    print(f"Total columns: {feat_df.shape[1]} (4 metadata + {numeric_df.shape[1]} acoustic features)")
    print(f"Errors/skipped: {len(errors)}")
    print(f"NaN/inf count: {nan_inf_count}")
    if errors:
        print("Sample errors:", errors[:5])


if __name__ == "__main__":
    main()