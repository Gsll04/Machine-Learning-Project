import csv
import wave
from pathlib import Path

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, sosfiltfilt

RAW_DIR = Path("data/raw")
FIG_DIR = Path("reports/figs")
CSV_PATH = Path("reports/signal_analysis_summary.csv")
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Expected raw recording protocol (used only for header verification)
TARGET_RAW_SAMPLE_RATE = 44100
TARGET_CHANNELS = 1
TARGET_SAMPLE_WIDTH_BYTES = 2  # 16-bit PCM

# 16 kHz analysis settings
# For 44.1 kHz test: SAMPLE_RATE=44100, N_FFT=2048, HOP_LENGTH=441, RMS_FRAME_LENGTH=1408
SAMPLE_RATE = 16000
N_FFT = 1024               # 16000 / 1024 = 15.625 Hz bin spacing (64 ms window)
HOP_LENGTH = 160           # 10 ms frame step
RMS_FRAME_LENGTH = 512     # 32 ms RMS energy window
HIGHPASS_HZ = 400          # Suppress DC offset, mains hum, and <400 Hz mic/room rumble
F_MIN_HZ, F_MAX_HZ = 500, 4000
ACTIVE_RMS_RATIO = 0.12
MIN_BURST_SEC, MIN_GAP_SEC = 0.05, 0.05
MIN_SLOPE_FRAMES = 5       # Minimum 50 ms voiced run for linear pitch slope

HIGHPASS_SOS = butter(4, HIGHPASS_HZ, btype="highpass", fs=SAMPLE_RATE, output="sos")


def inspect_wav_file(file_path: Path) -> tuple[bool, bool]:
    """Return (has_valid_wav_header, matches_expected_pcm_protocol)."""
    try:
        header = file_path.read_bytes()[:16]
        if header[:4] != b"RIFF" or header[8:12] != b"WAVE":
            return False, False
    except OSError:
        return False, False

    try:
        with wave.open(str(file_path), "rb") as wav_file:
            matches_protocol = (
                wav_file.getnchannels() == TARGET_CHANNELS
                and wav_file.getsampwidth() == TARGET_SAMPLE_WIDTH_BYTES
                and wav_file.getframerate() == TARGET_RAW_SAMPLE_RATE
            )
        return True, matches_protocol
    except (OSError, wave.Error):
        return True, False


def find_true_runs(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return start and exclusive end indices of contiguous True segments."""
    padded = np.concatenate(([False], mask.astype(bool), [False]))
    transitions = np.diff(padded.astype(int))
    return np.where(transitions == 1)[0], np.where(transitions == -1)[0]


def remove_dc_and_highpass(raw_signal: np.ndarray) -> np.ndarray:
    """Remove DC offset and apply a zero-phase 4th-order Butterworth high-pass filter."""
    centered = raw_signal.astype(np.float64) - float(np.mean(raw_signal))
    return sosfiltfilt(HIGHPASS_SOS, centered).astype(np.float32)


def compute_low_freq_energy_pct(raw_signal: np.ndarray, sample_rate: int) -> float:
    """Return percentage of raw signal power below HIGHPASS_HZ."""
    centered = raw_signal.astype(np.float64) - float(np.mean(raw_signal))
    power = np.abs(np.fft.rfft(centered)) ** 2
    freqs = np.fft.rfftfreq(len(centered), 1.0 / sample_rate)
    return 100.0 * float(np.sum(power[freqs < HIGHPASS_HZ])) / (float(np.sum(power)) + 1e-12)


def count_bursts(active_mask: np.ndarray, hop_sec: float) -> int:
    """Count whistle bursts after rejecting short clicks and merging short gaps."""
    starts, ends = find_true_runs(active_mask)
    segments = [[int(s), int(e)] for s, e in zip(starts, ends) if (e - s) * hop_sec >= MIN_BURST_SEC]
    if not segments:
        return 0
    merged = [segments[0]]
    for start_idx, end_idx in segments[1:]:
        if (start_idx - merged[-1][1]) * hop_sec < MIN_GAP_SEC:
            merged[-1][1] = end_idx
        else:
            merged.append([start_idx, end_idx])
    return len(merged)


def compute_stft_profile(stft_mag: np.ndarray, freqs_hz: np.ndarray, frame_mask: np.ndarray):
    """Average STFT magnitude over selected frames and return norm spectrum, peak, centroid, bandwidth."""
    mean_mag = np.mean(stft_mag[:, frame_mask], axis=1)
    band_mask = freqs_hz <= F_MAX_HZ
    band_freqs, band_mag = freqs_hz[band_mask], mean_mag[band_mask]
    mag_sum = float(np.sum(band_mag)) + 1e-12
    peak_hz = float(band_freqs[np.argmax(band_mag)])
    centroid_hz = float(np.sum(band_freqs * band_mag) / mag_sum)
    bandwidth_hz = float(np.sqrt(np.sum(((band_freqs - centroid_hz) ** 2) * band_mag) / mag_sum))
    norm_mag = band_mag / (float(np.max(band_mag)) + 1e-12)
    return norm_mag, peak_hz, centroid_hz, bandwidth_hz


def compute_within_burst_slope(times_sec: np.ndarray, f0_hz: np.ndarray, voiced_mask: np.ndarray) -> float:
    """Compute duration-weighted mean linear f0 slope (Hz/s) within contiguous voiced bursts."""
    starts, ends = find_true_runs(voiced_mask)
    weighted_sum, total_frames = 0.0, 0
    for start_idx, end_idx in zip(starts, ends):
        length = end_idx - start_idx
        if length < MIN_SLOPE_FRAMES:
            continue
        seg_times = times_sec[start_idx:end_idx] - times_sec[start_idx]
        weighted_sum += float(np.polyfit(seg_times, f0_hz[start_idx:end_idx], 1)[0]) * length
        total_frames += length
    return weighted_sum / total_frames if total_frames > 0 else float("nan")


def main():
    hop_sec = HOP_LENGTH / SAMPLE_RATE
    freqs_hz = np.fft.rfftfreq(N_FFT, 1.0 / SAMPLE_RATE)
    band_freqs = freqs_hz[freqs_hz <= F_MAX_HZ]
    representative_samples, class_spectrum_stats, summary_rows = [], [], []
    invalid_headers, protocol_mismatches = 0, 0

    for class_idx in range(1, 11):
        class_name = f"C{class_idx:02d}"
        class_folder = RAW_DIR / str(class_idx)
        candidate_files = sorted(
            path for path in class_folder.rglob("*") if path.is_file() and path.suffix.lower() == ".wav"
        ) if class_folder.exists() else []

        wav_paths = []
        for file_path in candidate_files:
            is_valid_wav, matches_protocol = inspect_wav_file(file_path)
            if not is_valid_wav:
                invalid_headers += 1
                continue
            if not matches_protocol:
                protocol_mismatches += 1
            wav_paths.append(file_path)
        if not wav_paths:
            continue

        valid_paths, filtered_spectra, raw_spectra, file_metrics = [], [], [], []
        for file_path in wav_paths:
            try:
                raw_signal, sample_rate = librosa.load(file_path, sr=SAMPLE_RATE, mono=True)
            except Exception as err:
                print(f"[Skipped] {file_path.name}: {err}")
                continue
            if len(raw_signal) < 256:
                continue

            low_freq_pct = compute_low_freq_energy_pct(raw_signal, sample_rate)
            filtered_signal = remove_dc_and_highpass(raw_signal)
            rms = librosa.feature.rms(y=filtered_signal, frame_length=RMS_FRAME_LENGTH, hop_length=HOP_LENGTH)[0]
            max_rms = float(np.max(rms))
            if max_rms < 1e-6:
                print(f"[Skipped silent] {file_path.name}")
                continue

            active_mask = rms > ACTIVE_RMS_RATIO * max_rms
            raw_stft = np.abs(librosa.stft(raw_signal, n_fft=N_FFT, hop_length=HOP_LENGTH))
            filtered_stft = np.abs(librosa.stft(filtered_signal, n_fft=N_FFT, hop_length=HOP_LENGTH))
            common_frames = min(filtered_stft.shape[1], len(active_mask))
            if not np.any(active_mask[:common_frames]):
                continue

            total_dur_sec = len(filtered_signal) / sample_rate
            active_dur_sec = min(total_dur_sec, float(np.sum(active_mask)) * hop_sec)
            silence_pct = max(0.0, 100.0 * (1.0 - active_dur_sec / total_dur_sec))
            burst_count = count_bursts(active_mask, hop_sec)

            raw_spectrum, *_ = compute_stft_profile(raw_stft, freqs_hz, np.ones(raw_stft.shape[1], dtype=bool))
            filtered_spectrum, peak_hz, centroid_hz, bandwidth_hz = compute_stft_profile(
                filtered_stft[:, :common_frames], freqs_hz, active_mask[:common_frames]
            )

            valid_paths.append(file_path)
            raw_spectra.append(raw_spectrum)
            filtered_spectra.append(filtered_spectrum)
            file_metrics.append((total_dur_sec, active_dur_sec, silence_pct, low_freq_pct,
                                 burst_count, peak_hz, centroid_hz, bandwidth_hz))

        if not valid_paths:
            continue

        # Raw files follow mono / 44.1 kHz / 16-bit PCM, so file size scales with total duration
        rep_path = sorted(valid_paths, key=lambda path: path.stat().st_size)[len(valid_paths) // 2]
        rep_raw, sample_rate = librosa.load(rep_path, sr=SAMPLE_RATE, mono=True)
        rep_filtered = remove_dc_and_highpass(rep_raw)
        rep_rms = librosa.feature.rms(y=rep_filtered, frame_length=RMS_FRAME_LENGTH, hop_length=HOP_LENGTH)[0]
        rep_threshold = ACTIVE_RMS_RATIO * (float(np.max(rep_rms)) + 1e-12)
        rep_active = rep_rms > rep_threshold
        rep_rms_times = librosa.times_like(rep_rms, sr=sample_rate, hop_length=HOP_LENGTH)
        rep_total_sec = len(rep_filtered) / sample_rate
        rep_active_sec = min(rep_total_sec, float(np.sum(rep_active)) * hop_sec)
        rep_bursts = count_bursts(rep_active, hop_sec)

        f0_hz, voiced_flags, _ = librosa.pyin(
            rep_filtered, fmin=F_MIN_HZ, fmax=F_MAX_HZ, sr=sample_rate, frame_length=N_FFT, hop_length=HOP_LENGTH
        )
        n_frames = min(len(f0_hz), len(voiced_flags), len(rep_active), len(rep_rms_times))
        voiced_mask = voiced_flags[:n_frames] & rep_active[:n_frames] & np.isfinite(f0_hz[:n_frames])
        f0_plot_hz = np.where(voiced_mask, f0_hz[:n_frames], np.nan)
        f0_values = f0_hz[:n_frames][voiced_mask]
        within_slope = compute_within_burst_slope(rep_rms_times[:n_frames], f0_hz[:n_frames], voiced_mask)

        representative_samples.append((
            class_name, rep_filtered, sample_rate, rep_rms, rep_threshold, rep_active,
            rep_rms_times, rep_rms_times[:n_frames], f0_plot_hz, rep_total_sec, rep_active_sec, rep_bursts,
        ))
        means = np.mean(file_metrics, axis=0)
        class_spectrum_stats.append((
            class_name, len(valid_paths), np.mean(filtered_spectra, axis=0), np.std(filtered_spectra, axis=0),
            np.mean(raw_spectra, axis=0), float(means[5]), float(means[6]), float(means[7]),
        ))
        summary_rows.append({
            "class": class_name, "n_files": len(valid_paths), "rep_file": rep_path.name,
            "total_dur_s": round(float(means[0]), 3), "active_dur_s": round(float(means[1]), 3),
            "silence_pct": round(float(means[2]), 1), "low_freq_pct": round(float(means[3]), 2),
            "bursts_mean": round(float(means[4]), 2), "peak_hz": round(float(means[5]), 1),
            "centroid_hz": round(float(means[6]), 1), "bandwidth_hz": round(float(means[7]), 1),
            "rep_f0_median_hz": round(float(np.median(f0_values)), 1) if len(f0_values) else "",
            "rep_within_burst_slope_hz_s": round(within_slope, 1) if np.isfinite(within_slope) else "",
        })
        print(f"[{class_name}] {len(valid_paths)} valid files (representative: {rep_path.name})")

    if not representative_samples:
        raise RuntimeError("No valid WAV files found under data/raw.")

    print(
        f"Header audit -> invalid WAV headers skipped: {invalid_headers} | "
        f"PCM protocol mismatches (expected {TARGET_RAW_SAMPLE_RATE} Hz, {TARGET_CHANNELS} ch, "
        f"{TARGET_SAMPLE_WIDTH_BYTES * 8}-bit): {protocol_mismatches}"
    )

    # 1) Time domain (filtered waveform + RMS + active mask) and time-frequency (spectrogram + pYIN f0)
    fig, axes = plt.subplots(5, 4, figsize=(16.5, 13.0))
    spec_mesh = None
    for plot_idx, (class_name, sig, sr, rms, thr, active, rms_t, f0_t, f0_plot, tot_s, act_s, bursts) in enumerate(representative_samples):
        ax_wave, ax_spec = axes[plot_idx // 2, (plot_idx % 2) * 2], axes[plot_idx // 2, (plot_idx % 2) * 2 + 1]
        max_amp = max(float(np.max(np.abs(sig))), 1e-4)
        ax_wave.fill_between(rms_t, -max_amp * 1.08, max_amp * 1.08, where=active, color="#bbf7d0", alpha=0.55, label="Active region")
        ax_wave.plot(np.arange(len(sig)) / sr, sig, color="#1d4ed8", linewidth=0.45, alpha=0.65, label="Waveform (400 Hz HP)")
        ax_wave.plot(rms_t, rms, color="#ea580c", linewidth=1.15, zorder=3, label="RMS envelope")
        ax_wave.axhline(thr, color="#15803d", linestyle="--", linewidth=0.8, label="Threshold")
        ax_wave.set(ylim=(-max_amp * 1.08, max_amp * 1.08), xlabel="Time (s)", ylabel="Amplitude")
        ax_wave.set_title(f"{class_name} | {tot_s:.2f}s (active {act_s:.2f}s) | {bursts} burst(s)", fontsize=8.2)

        stft_mag = np.abs(librosa.stft(sig, n_fft=N_FFT, hop_length=HOP_LENGTH))
        spec_db = librosa.amplitude_to_db(stft_mag, ref=max(float(np.max(stft_mag)), 1e-8))
        spec_mesh = librosa.display.specshow(
            spec_db, sr=sr, hop_length=HOP_LENGTH, x_axis="time", y_axis="hz", vmin=-80, vmax=0, cmap="magma", ax=ax_spec
        )
        # Black outline keeps the teal f0 contour readable over bright spectrogram ridges
        ax_spec.plot(f0_t, f0_plot, color="black", linewidth=2.3, alpha=0.85)
        ax_spec.plot(f0_t, f0_plot, color="#00f5d4", linewidth=1.1, label="pYIN f0")
        ax_spec.set(ylim=(0, F_MAX_HZ), xlabel="Time (s)", ylabel="Frequency (Hz)")
        ax_spec.set_title(f"{class_name} Spectrogram + f0 (400 Hz HP)", fontsize=8.2)

    for empty_idx in range(len(representative_samples), 10):
        axes[empty_idx // 2, (empty_idx % 2) * 2].axis("off")
        axes[empty_idx // 2, (empty_idx % 2) * 2 + 1].axis("off")

    wave_handles, wave_labels = axes[0, 0].get_legend_handles_labels()
    spec_handles, spec_labels = axes[0, 1].get_legend_handles_labels()
    fig.legend(wave_handles + spec_handles, wave_labels + spec_labels, loc="upper center", ncol=5, fontsize=8.5, frameon=False)
    fig.tight_layout(rect=[0, 0, 0.935, 0.96])
    fig.colorbar(spec_mesh, cax=fig.add_axes([0.945, 0.12, 0.014, 0.76]), format="%+2.0f dB")
    plt.savefig(FIG_DIR / "signal_overview_c01_c10.png", dpi=300)
    plt.close()

    # 2) Class-mean normalized STFT spectrum (2x5 grid, 0-4 kHz)
    fig, axes = plt.subplots(2, 5, figsize=(15.5, 6.0), sharex=True, sharey=True)
    flat_axes = axes.ravel()
    for idx, (class_name, count, mean_filt, std_filt, mean_raw, peak_hz, centroid_hz, bw_hz) in enumerate(class_spectrum_stats):
        ax = flat_axes[idx]
        ax.axvspan(max(0.0, centroid_hz - bw_hz), min(float(F_MAX_HZ), centroid_hz + bw_hz),
                   color="#fdba74", alpha=0.22, label="BW range (centroid ± BW)")
        ax.fill_between(band_freqs, np.clip(mean_filt - std_filt, 0.0, None), np.clip(mean_filt + std_filt, 0.0, 1.08),
                        color="#5eead4", alpha=0.35, label="Filtered active ± std")
        ax.plot(band_freqs, mean_raw, color="#6b7280", linestyle=":", linewidth=1.0, label="Raw mean (unfiltered)")
        ax.plot(band_freqs, mean_filt, color="#0f766e", linewidth=1.25, label="Filtered active mean")
        ax.axvline(peak_hz, color="#dc2626", linestyle="--", linewidth=0.9, label="Mean peak")
        ax.axvline(centroid_hz, color="#ea580c", linestyle="-.", linewidth=0.9, label="Centroid")
        ax.set_ylim(0, 1.08)
        ax.set_title(f"{class_name} (n={count})\npeak: {peak_hz:.0f} Hz | BW: {bw_hz:.0f} Hz", fontsize=8.5)
        ax.grid(alpha=0.25)
        if idx >= 5:
            ax.set_xlabel("Frequency (Hz)", fontsize=8)
        if idx % 5 == 0:
            ax.set_ylabel("Norm. Amplitude", fontsize=8)
    for ax in flat_axes[len(class_spectrum_stats):]:
        ax.axis("off")

    legend_handles, legend_labels = flat_axes[0].get_legend_handles_labels()
    fig.suptitle(f"C01-C10 Class-Mean Normalized STFT Spectrum (0-{F_MAX_HZ // 1000} kHz, SR={SAMPLE_RATE} Hz)", y=0.975)
    fig.legend(legend_handles, legend_labels, loc="upper center", ncol=6, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.925))
    fig.tight_layout(rect=[0, 0, 1, 0.87])
    plt.savefig(FIG_DIR / "spectrum_grid_c01_c10.png", dpi=300)
    plt.close()

    with CSV_PATH.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"Done: {len(representative_samples)} classes | {FIG_DIR} | {CSV_PATH}")


if __name__ == "__main__":
    main()