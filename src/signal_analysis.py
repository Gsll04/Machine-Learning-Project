from pathlib import Path
import librosa
import matplotlib.pyplot as plt
import numpy as np

raw_dir = Path("data/raw")
out_dir = Path("reports/figs")
out_dir.mkdir(parents=True, exist_ok=True)

def is_valid_wav(p: Path) -> bool:
    try:
        header = p.read_bytes()[:16]
        return header[:4] == b"RIFF" and header[8:12] == b"WAVE"
    except Exception:
        return False

samples = []
for idx in range(1, 11):
    cls_name = f"C{idx:02d}"
    folder = raw_dir / str(idx)
    wavs = sorted([p for p in folder.rglob("*.wav") if is_valid_wav(p)]) if folder.exists() else []
    if wavs:
        y, sr = librosa.load(wavs[0], sr=16000, mono=True)
        samples.append((cls_name, wavs[0].name, y, sr))

if not samples:
    raise RuntimeError("data/raw altinda gecerli WAV bulunamadi.")

# 1) Dalga formu + Spektrogram (ilk 5 ve sonraki 5 sinif icin ozet)
fig, axes = plt.subplots(5, 4, figsize=(15, 11))
for i in range(5):
    for j in range(2):
        k = i * 2 + j
        if k >= len(samples):
            continue
        cls_name, fname, y, sr = samples[k]
        t = np.arange(len(y)) / sr
        ax_w = axes[i, j * 2]
        ax_s = axes[i, j * 2 + 1]

        ax_w.plot(t, y, color="#1d4ed8", linewidth=0.7)
        ax_w.set_title(f"{cls_name} Dalga", fontsize=8.5)
        ax_w.set_xlabel("s", fontsize=7)

        S = librosa.amplitude_to_db(np.abs(librosa.stft(y, n_fft=512, hop_length=160)) + 1e-6, ref=np.max)
        ax_s.imshow(S, origin="lower", aspect="auto", cmap="magma")
        ax_s.set_title(f"{cls_name} Spektrogram", fontsize=8.5)

plt.tight_layout()
plt.savefig(out_dir / "signal_overview_c01_c10.png", dpi=180)
plt.close()

# 2) Ortalama FFT genlik spektrumu (C01-C10)
fig, ax = plt.subplots(figsize=(10, 4.5))
for cls_name, _, y, sr in samples:
    fft_mag = np.abs(np.fft.rfft(y * np.hanning(len(y))))
    freqs = np.fft.rfftfreq(len(y), 1.0 / sr)
    mask = freqs <= 6000
    norm_mag = fft_mag[mask] / (np.max(fft_mag[mask]) + 1e-8)
    ax.plot(freqs[mask], norm_mag, label=cls_name, linewidth=1.1)

ax.set_title("C01-C10 Temsili Normalize FFT Spektrumu (0-6 kHz)")
ax.set_xlabel("Frekans (Hz)")
ax.set_ylabel("Normalize Genlik")
ax.legend(ncol=5, fontsize=8)
plt.tight_layout()
plt.savefig(out_dir / "spectrum_grid_c01_c10.png", dpi=180)
plt.close()

print(f"Tamamlandi: {len(samples)} sinif icin grafikler reports/figs altina kaydedildi.")
