from pathlib import Path
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

META_COLS = {
    "file_path", "participant_id", "command_norm", "folder_class",
    "label", "speaker_id", "split", "group", "error",
}

def main():
    feat_path = Path("data/processed/features.csv")
    if not feat_path.exists():
        print("features.csv bulunamadi.")
        return

    df = pd.read_csv(feat_path)
    out_dir = Path("reports/figs_calibrated")
    out_dir.mkdir(parents=True, exist_ok=True)

    group_col = "participant_id" if "participant_id" in df.columns else "speaker_id"
    target_col = "command_norm" if "command_norm" in df.columns else "label"

    # 1) Speaker & RMS summary (anonymized P01..Pn)
    if group_col in df.columns and "rms_mean" in df.columns:
        uniq_groups = sorted(df[group_col].astype(str).unique())
        anon_map = {g: f"P{i+1:02d}" for i, g in enumerate(uniq_groups)}
        tmp = df.copy()
        tmp["anon_participant"] = tmp[group_col].astype(str).map(anon_map)
        summary = (
            tmp.groupby("anon_participant", as_index=False)
            .agg(
                samples=("rms_mean", "count"),
                rms_mean_avg=("rms_mean", "mean"),
                rms_std_avg=("rms_mean", "std"),
                trim_dur_avg=("trim_duration_sec", "mean") if "trim_duration_sec" in tmp.columns else ("rms_mean", "count"),
            )
        )
        summary.to_csv(Path("reports/speaker_rms_summary.csv"), index=False)
        print("Kaydedildi: reports/speaker_rms_summary.csv")

    # 2) Calibrated spectrogram & per-class FFT from sample audio files
    if "file_path" in df.columns and target_col in df.columns:
        classes = sorted(df[target_col].astype(str).unique())
        fig, axes = plt.subplots(2, 5, figsize=(16, 6), sharex=True, sharey=True)
        axes = axes.ravel()
        sr_target = 16000
        n_fft = 1024
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr_target)

        for idx, cls in enumerate(classes[:10]):
            sub = df[df[target_col].astype(str) == cls]
            spectra = []
            sample_audio = None
            for p_str in sub["file_path"].dropna().head(15):
                p = Path(str(p_str))
                if not p.exists():
                    continue
                try:
                    y, sr = librosa.load(p, sr=sr_target, mono=True)
                    if y.size < n_fft:
                        continue
                    if sample_audio is None:
                        sample_audio = y
                    mag = np.abs(np.fft.rfft(y[:n_fft] * np.hanning(n_fft)))
                    mag = mag / (np.max(mag) + 1e-8)
                    spectra.append(mag)
                except Exception:
                    continue

            ax = axes[idx]
            if spectra:
                mean_mag = np.mean(spectra, axis=0)
                ax.plot(freqs / 1000.0, mean_mag, linewidth=1.2)
                ax.set_title(cls)
                ax.set_xlim(0, 8)
                ax.set_ylim(0, 1.05)
                if idx >= 5:
                    ax.set_xlabel("Frequency (kHz)")
                if idx % 5 == 0:
                    ax.set_ylabel("Norm. Mag.")
            else:
                ax.set_title(f"{cls} (no audio)")

            if idx == 0 and sample_audio is not None:
                fig_s, ax_s = plt.subplots(figsize=(7, 3.5))
                S_db = librosa.amplitude_to_db(
                    np.abs(librosa.stft(sample_audio, n_fft=1024, hop_length=256)), ref=np.max
                )
                img = librosa.display.specshow(
                    S_db, sr=sr_target, hop_length=256, x_axis="time", y_axis="hz", ax=ax_s
                )
                ax_s.set_ylim(0, 8000)
                ax_s.set_title(f"Calibrated Spectrogram ({cls})")
                fig_s.colorbar(img, ax=ax_s, format="%+2.0f dB")
                fig_s.tight_layout()
                fig_s.savefig(out_dir / f"spectrogram_{cls}_sec_hz.png", dpi=150)
                plt.close(fig_s)

        fig.suptitle("Per-Class Mean FFT Spectra (Calibrated kHz)")
        fig.tight_layout()
        fig.savefig(out_dir / "fft_per_class_grid.png", dpi=150)
        plt.close(fig)
        print(f"Grafikler kaydedildi: {out_dir}")

if __name__ == "__main__":
    main()
