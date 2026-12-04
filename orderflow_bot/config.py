import os, json, threading
from pathlib import Path

STATE_DIR = Path(os.getenv("STATE_DIR", "state"))
STATE_DIR.mkdir(parents=True, exist_ok=True)

DEFAULTS = {
    "enabled": True, "entry_tf": "5m", "rr_target": 2.0, "min_score": 7,
    "allow_long": True, "allow_short": True,
    "setup_fade": True, "setup_breakout": True, "setup_lvn": True,
    "use_heatmap": True, "top_n": 15, "cooldown_min": 45,
    "min_rr": 1.5, "max_risk_atr": 3.5, "va_pct": 70,
}


def load_json(name, default):
    p = STATE_DIR / f"{name}.json"
    try:
        return json.loads(p.read_text())
    except Exception:
        return default


def save_json(name, data):
    p = STATE_DIR / f"{name}.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1, default=str))
    tmp.replace(p)


class Settings:
    def __init__(self):
        self.lock = threading.Lock()
        self.d = {**DEFAULTS, **load_json("settings", {})}

    def get(self):
        with self.lock:
            return dict(self.d)

    def set(self, k, v):
        with self.lock:
            self.d[k] = v
            save_json("settings", self.d)
