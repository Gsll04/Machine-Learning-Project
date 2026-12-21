import argparse
import json
import time
from pathlib import Path

COMMAND_MAP = {
    "C01": "Volume Up",
    "C02": "Volume Down",
    "C03": "Play / Pause",
    "C04": "Next",
    "C05": "Previous",
    "C06": "Scroll Up",
    "C07": "Scroll Down",
    "C08": "Left",
    "C09": "Right",
    "C10": "Enter / Select",
}

class WhistleController:
    def __init__(self, config_path: Path, confidence_threshold: float = 0.75, cooldown_sec: float = 1.2, dry_run: bool = True):
        self.cfg = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
        self.conf_threshold = confidence_threshold
        self.cooldown_sec = cooldown_sec
        self.dry_run = dry_run
        self.armed = False
        self.last_exec_time = 0.0

    def process_prediction(self, pred_class: str, confidence: float) -> str:
        now = time.monotonic()

        # Güvenlik 1: Aktivasyon modu (C10 ile sistemi aç)
        if not self.armed:
            if pred_class == "C10" and confidence >= self.conf_threshold:
                self.armed = True
                self.last_exec_time = now
                return "[ARMED] Aktivasyon modu acildi (C10)."
            return f"[IGNORED] Sistem beklemede (pred={pred_class}, conf={confidence:.2f})."

        # Güvenlik 2: Güven eşiği
        if confidence < self.conf_threshold:
            return f"[REJECTED] Dusuk guven (pred={pred_class}, conf={confidence:.2f} < {self.conf_threshold:.2f})."

        # Güvenlik 3: Bekleme süresi (cooldown)
        if (now - self.last_exec_time) < self.cooldown_sec:
            return f"[COOLDOWN] Bekleme suresi aktif (pred={pred_class})."

        self.last_exec_time = now
        action = COMMAND_MAP.get(pred_class, "Unknown")
        mode_tag = "DRY-RUN" if self.dry_run else "EXEC"
        return f"[{mode_tag}] {pred_class} -> {action} (conf={confidence:.2f})"

def main():
    parser = argparse.ArgumentParser(description="Fiyu! SCM-DL gercek zamanli islik kontrol hatti (prototip)")
    parser.add_argument("--config", type=Path, default=Path("checkpoints/scmdl_config.json"))
    parser.add_argument("--threshold", type=float, default=0.75)
    parser.add_argument("--cooldown", type=float, default=0.2)
    parser.add_argument("--execute", action="store_true", help="Varsayilan dry-run yerine komut calistirma modunu acar")
    args = parser.parse_args()

    ctrl = WhistleController(
        config_path=args.config,
        confidence_threshold=args.threshold,
        cooldown_sec=args.cooldown,
        dry_run=not args.execute,
    )

    demo_stream = [
        ("C01", 0.90),  # armed degilken yok sayilmali
        ("C10", 0.88),  # aktive et
        ("C01", 0.55),  # dusuk guvenle reddedilmeli
        ("C01", 0.92),  # Volume Up
        ("C02", 0.95),  # cooldown icinde yakalanabilir
        ("C03", 0.86),  # Play / Pause
    ]

    for cls_id, conf in demo_stream:
        print(ctrl.process_prediction(cls_id, conf))
        time.sleep(0.25)

if __name__ == "__main__":
    main()
