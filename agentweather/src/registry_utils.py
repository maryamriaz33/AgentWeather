import numpy as np

GAIN, SKILL = "rmse_gain_vs_naive", "brier_skill"      # % better than the simple baseline, measured on the same validation rows

def _num(m, key):
    try:
        v = float((m.training_metrics or {})[key])
        return v if np.isfinite(v) else None
    except Exception:
        return None

def best_model(mr, name, rain=False):
    """The registered version with the highest improvement over the simple baseline.
    The improvement is measured on the validation rows of the run that produced the version, so versions trained on different
    windows are comparable. Falls back to the old rule (lowest RMSE / Brier) for versions saved before these metrics existed."""
    key, legacy, ldir = (SKILL, "brier", "min") if rain else (GAIN, "rmse", "min")
    try:
        scored = [(g, int(getattr(m, "version", 0) or 0), m) for m in mr.get_models(name) for g in [_num(m, key)] if g is not None]
        if scored:
            dated = [s for s in scored if _num(s[2], "val_rows") is not None]      # versions that record their validation window come first
            return max(dated or scored, key=lambda t: (t[0], t[1]))[2]
    except Exception:
        pass
    for k, d in ((key, "max"), (legacy, ldir)):
        try:
            m = mr.get_best_model(name, k, d)
            if m is not None:
                return m
        except Exception:
            continue
    raise KeyError(f"no registered model {name}")