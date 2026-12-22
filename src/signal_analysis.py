import csv
from pathlib import Path
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

RAW_DIR = Path("data/raw")
FIG_DIR = Path("reports/figs")
CSV_PATH = Path("reports/signal_analysis_summary.csv")
FIG_DIR.mkdir(parents=True, exist_ok=True)

# 16 kHz ayarları (44.1 kHz testi için: SR=44100, N_FFT=2048, HOP=441, RMS_FRAME=1408)
SR, N_FFT, HOP, RMS_FRAME = 16000, 1024, 160, 512
F_MIN, F_MAX = 500, 4000
ACTIVE_RATIO, TRIM_DB = 0.12, 25
FREQ_GRID = np.linspace(0, F_MAX, 801)  # 5 Hz adımlı ortak frekans ekseni


def is_valid_wav(path: Path) -> bool:
    try:
        header = path.read_bytes()[:16]
        return header[:4] == b"RIFF" and header[8:12] == b"WAVE"
    except OSError:
        return False


def count_bursts(active: np.ndarray, hop_s: float) -> int:
    padded = np.concatenate(([False], active, [False]))
    diffs = np.diff(padded.astype(int))
    starts, ends = np.where(diffs == 1)[0], np.where(diffs == -1)[0]
    segs = [[s, e] for s, e in zip(starts, ends) if (e - s) * hop_s >= 0.05]
    if not segs:
        return 0
    merged = [segs[0]]
    for s, e in segs[1:]:
        if (s - merged[-1][1]) * hop_s < 0.05:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    return len(merged)


def fft_profile(y: np.ndarray, sr: int):
    sig = y * np.hanning(len(y))
    mag = np.abs(np.fft.rfft(sig))
    freqs = np.fft.rfftfreq(len(sig), 1.0 / sr)
    mask = freqs <= F_MAX
    f, m = freqs[mask], mag[mask]
    m_sum = float(np.sum(m)) + 1e-12
    peak = float(f[np.argmax(m)])
    cent = float(np.sum(f * m) / m_sum)
    bw = float(np.sqrt(np.sum(((f - cent) ** 2) * m) / m_sum))
    norm = np.interp(FREQ_GRID, f, m / (float(np.max(m)) + 1e-12))
    return norm, peak, cent, bw


def main():
    hop_s = HOP / SR
    reps, fft_stats, summary = [], [], []

    for idx in range(1, 11):
        cls_name = f"C{idx:02d}"
        folder = RAW_DIR / str(idx)
        wavs = sorted(
            p for p in folder.rglob("*")
            if p.is_file() and p.suffix.lower() == ".wav" and is_valid_wav(p)
        ) if folder.exists() else []
        if not wavs:
            continue

        valid_paths, spec_trim, spec_raw, metrics = [], [], [], []
        for p in wavs:
            try:
                y, sr = librosa.load(p, sr=SR, mono=True)
            except Exception as err:
                print(f"[Atlandi] {p.name}: {err}")
                continue
            if len(y) < 256:
                continue

            rms = librosa.feature.rms(y=y, frame_length=RMS_FRAME, hop_length=HOP)[0]
            active = rms > ACTIVE_RATIO * (float(np.max(rms)) + 1e-12)
            total_s = len(y) / sr
            active_s = min(total_s, float(np.sum(active)) * hop_s)
            bursts = count_bursts(active, hop_s)

            y_trim, _ = librosa.effects.trim(y, top_db=TRIM_DB)
            sp_raw, *_ = fft_profile(y, sr)
            sp_trim, peak, cent, bw = fft_profile(y_trim if len(y_trim) >= 256 else y, sr)

            valid_paths.append(p)
            spec_raw.append(sp_raw)
            spec_trim.append(sp_trim)
            metrics.append((total_s, active_s, bursts, peak, cent, bw))

        if not valid_paths:
            continue

        # Mono, 44.1 kHz, 16-bit PCM olduğundan dosya boyutu süreyle orantılıdır
        rep_path = sorted(valid_paths, key=lambda p: p.stat().st_size)[len(valid_paths) // 2]
        y, sr = librosa.load(rep_path, sr=SR, mono=True)
        rms = librosa.feature.rms(y=y, frame_length=RMS_FRAME, hop_length=HOP)[0]
        thr = ACTIVE_RATIO * (float(np.max(rms)) + 1e-12)
        active = rms > thr
        t_r = librosa.times_like(rms, sr=sr, hop_length=HOP)
        total_s = len(y) / sr
        active_s = min(total_s, float(np.sum(active)) * hop_s)
        bursts = count_bursts(active, hop_s)

        f0, voiced, _ = librosa.pyin(y, fmin=F_MIN, fmax=F_MAX, sr=sr, frame_length=N_FFT, hop_length=HOP)
        n = min(len(f0), len(voiced), len(active), len(t_r))
        mask_f0 = voiced[:n] & active[:n] & np.isfinite(f0[:n])
        f0_plot = np.where(mask_f0, f0[:n], np.nan)
        f0_vals, t_vals = f0[:n][mask_f0], t_r[:n][mask_f0]
        slope = float(np.polyfit(t_vals - t_vals[0], f0_vals, 1)[0]) if len(f0_vals) >= 2 else float("nan")

        reps.append((cls_name, y, sr, rms, thr, active, t_r, t_r[:n], f0_plot, total_s, active_s, bursts))
        means = np.mean(metrics, axis=0)
        fft_stats.append((
            cls_name, len(valid_paths), np.mean(spec_trim, axis=0),
            np.std(spec_trim, axis=0), np.mean(spec_raw, axis=0),
            float(means[3]), float(means[4]), float(means[5]),
        ))
        summary.append({
            "class": cls_name, "n_files": len(valid_paths), "rep_file": rep_path.name,
            "total_dur_s": round(float(means[0]), 3), "active_dur_s": round(float(means[1]), 3),
            "bursts_mean": round(float(means[2]), 2), "peak_hz": round(float(means[3]), 1),
            "centroid_hz": round(float(means[4]), 1), "bandwidth_hz": round(float(means[5]), 1),
            "rep_f0_med_hz": round(float(np.median(f0_vals)), 1) if len(f0_vals) else "",
            "rep_f0_slope_hz_s": round(slope, 1) if np.isfinite(slope) else "",
        })
        print(f"[{cls_name}] {len(valid_paths)} dosya (temsili: {rep_path.name})")

    if not reps:
        raise RuntimeError("data/raw altinda gecerli WAV bulunamadi.")

    # 1) Zaman alanı (dalga + RMS + aktif bölge) ve zaman-frekans (spektrogram + pYIN f0)
    fig, axes = plt.subplots(5, 4, figsize=(16.5, 13.0))
    mesh = None
    for k, (cls_name, y, sr, rms, thr, active, t_r, t_f0, f0_plot, total_s, active_s, bursts) in enumerate(reps):
        ax_w, ax_s = axes[k // 2, (k % 2) * 2], axes[k // 2, (k % 2) * 2 + 1]
        amp = max(float(np.max(np.abs(y))), 1e-4)
        ax_w.fill_between(t_r, -amp * 1.08, amp * 1.08, where=active, color="#bbf7d0", alpha=0.55, label="Aktif")
        ax_w.plot(np.arange(len(y)) / sr, y, color="#1d4ed8", linewidth=0.45, alpha=0.65, label="Dalga")
        ax_w.plot(t_r, rms, color="#ea580c", linewidth=1.15, label="RMS")
        ax_w.axhline(thr, color="#15803d", linestyle="--", linewidth=0.8, label="Esik")
        ax_w.set(ylim=(-amp * 1.08, amp * 1.08), xlabel="Zaman (s)", ylabel="Genlik")
        ax_w.set_title(f"{cls_name} | {total_s:.2f}s (aktif {active_s:.2f}s) | {bursts} vurus", fontsize=8.2)

        S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP))
        S_db = librosa.amplitude_to_db(S, ref=max(float(np.max(S)), 1e-8))
        mesh = librosa.display.specshow(
            S_db, sr=sr, hop_length=HOP, x_axis="time", y_axis="hz",
            vmin=-80, vmax=0, cmap="magma", ax=ax_s,
        )
        ax_s.plot(t_f0, f0_plot, color="#22d3ee", linewidth=1.15, label="pYIN f0")
        ax_s.set(ylim=(0, F_MAX), xlabel="Zaman (s)", ylabel="Frekans (Hz)")
        ax_s.set_title(f"{cls_name} Spektrogram + f0", fontsize=8.2)

    for k in range(len(reps), 10):
        axes[k // 2, (k % 2) * 2].axis("off")
        axes[k // 2, (k % 2) * 2 + 1].axis("off")

    hw, lw = axes[0, 0].get_legend_handles_labels()
    hs, ls = axes[0, 1].get_legend_handles_labels()
    fig.legend(hw + hs, lw + ls, loc="upper center", ncol=5, fontsize=8.5, frameon=False)
    fig.tight_layout(rect=[0, 0, 0.935, 0.96])
    fig.colorbar(mesh, cax=fig.add_axes([0.945, 0.12, 0.014, 0.76]), format="%+2.0f dB")
    plt.savefig(FIG_DIR / "signal_overview_c01_c10.png", dpi=300)
    plt.close()

    # 2) Sınıf ortalaması normalize FFT spektrumu (2x5 alt grafik, 0-4 kHz)
    fig, axes = plt.subplots(2, 5, figsize=(15.5, 6.0), sharex=True, sharey=True)
    flat = axes.ravel()
    for i, (cls_name, n_files, mean_t, std_t, mean_r, peak, cent, bw) in enumerate(fft_stats):
        ax = flat[i]
        ax.axvspan(max(0, cent - bw), min(F_MAX, cent + bw), color="#fdba74", alpha=0.22, label="BW araligi")
        ax.fill_between(FREQ_GRID, np.clip(mean_t - std_t, 0, None), np.clip(mean_t + std_t, 0, 1.08),
                        color="#5eead4", alpha=0.35, label="Aktif ± std")
        ax.plot(FREQ_GRID, mean_r, color="#6b7280", linestyle=":", linewidth=1.0, label="Ham ort.")
        ax.plot(FREQ_GRID, mean_t, color="#0f766e", linewidth=1.25, label="Aktif ort.")
        ax.axvline(peak, color="#dc2626", linestyle="--", linewidth=0.9, label="Ort. tepe")
        ax.axvline(cent, color="#ea580c", linestyle="-.", linewidth=0.9, label="Centroid")
        ax.set_ylim(0, 1.08)
        ax.set_title(f"{cls_name} (n={n_files})\ntepe: {peak:.0f} Hz | BW: {bw:.0f} Hz", fontsize=8.5)
        ax.grid(alpha=0.25)
        if i >= 5:
            ax.set_xlabel("Frekans (Hz)", fontsize=8)
        if i % 5 == 0:
            ax.set_ylabel("Norm. Genlik", fontsize=8)
    for ax in flat[len(fft_stats):]:
        ax.axis("off")

    h, l = flat[0].get_legend_handles_labels()
    fig.suptitle(f"C01-C10 Sinif Ortalamasi Normalize FFT (0-{F_MAX // 1000} kHz, SR={SR} Hz)", y=0.975)
    fig.legend(h, l, loc="upper center", ncol=6, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.925))
    fig.tight_layout(rect=[0, 0, 1, 0.87])
    plt.savefig(FIG_DIR / "spectrum_grid_c01_c10.png", dpi=300)
    plt.close()

    with CSV_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)

    print(f"Tamamlandi: {len(reps)} sinif | {FIG_DIR} | {CSV_PATH}")


if __name__ == "__main__":
    main()