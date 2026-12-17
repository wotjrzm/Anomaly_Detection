"""Config loading, seeding, device selection and result I/O shared by all experiments."""
import copy
import json
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "default.yaml"


def deep_merge(base, override):
    """Recursively merge `override` into a copy of `base` (unknown keys are rejected)."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if key not in out:
            raise KeyError(f"Unknown config key: {key}")
        if isinstance(value, dict) and isinstance(out[key], dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path=DEFAULT_CONFIG, quick=False):
    with Path(path).open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    quick_cfg = cfg.pop("quick", {}) or {}
    if quick:
        cfg = deep_merge(cfg, quick_cfg)
    cfg["quick"] = bool(quick)
    return cfg


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_run_dir(results_root, experiment, quick=False):
    """results/<experiment>/<timestamp>[-quick]/ — a new folder every run, never overwritten."""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = Path(results_root) / experiment / (stamp + ("-quick" if quick else ""))
    suffix = 1
    while run_dir.exists():
        run_dir = run_dir.with_name(f"{run_dir.name}_{suffix}")
        suffix += 1
    run_dir.mkdir(parents=True)
    return run_dir


def _to_builtin(obj):
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Not JSON serialisable: {type(obj)}")


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=_to_builtin)


def load_json(path):
    with Path(path).open(encoding="utf-8") as f:
        return json.load(f)


def save_yaml(obj, path):
    with Path(path).open("w", encoding="utf-8") as f:
        yaml.safe_dump(obj, f, sort_keys=False, allow_unicode=True)


def load_yaml_or_none(path):
    path = Path(path)
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def write_text(text, path):
    Path(path).write_text(text, encoding="utf-8")


def markdown_table(df, floatfmt="{:.4f}"):
    """Minimal DataFrame -> markdown table (avoids the optional `tabulate` dependency)."""
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for row in df.itertuples(index=False):
        cells = [floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
