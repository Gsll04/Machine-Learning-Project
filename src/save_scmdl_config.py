import json
from pathlib import Path
import torch

ckpt_dir = Path("checkpoints")
ckpt_dir.mkdir(parents=True, exist_ok=True)

config = {
    "project": "Fiyu! Whistle-Controlled Computer (SCM-DL)",
    "reference": "D. Abidin and M. G. Erdem, IEEE Access, vol. 13, pp. 71148-71172, 2025",
    "doi": "10.1109/ACCESS.2025.3562551",
    "classes": [f"C{i:02d}" for i in range(1, 11)],
    "dataset": {
        "raw_records": 1469,
        "excluded_records": 10,
        "excluded_reason": "ftypM4A container in participant 200316053 (C01-C10)",
        "valid_records": 1459,
        "feature_count": 47,
        "sampling_rate_hz": 16000,
    },
    "seed": 42,
    "torch_version": torch.__version__,
    "splits": {
        "mixed_user": {"train": 1167, "test": 292, "best_baseline_macro_f1": 0.5370, "scmdl_macro_f1": 0.5281},
        "unseen_user": {"train": 1081, "test": 378, "test_participants": 12, "overlap": 0, "best_baseline_macro_f1": 0.2150, "scmdl_macro_f1": 0.2310},
    },
    "realtime_safety": {
        "activation_mode": True,
        "confidence_threshold": 0.75,
        "cooldown_sec": 1.2,
    },
}

cfg_path = ckpt_dir / "scmdl_config.json"
cfg_path.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
print("Kaydedildi:", cfg_path)
