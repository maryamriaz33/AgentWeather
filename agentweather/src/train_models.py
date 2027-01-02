import os
import time
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from statsmodels.tsa.statespace.sarimax import SARIMAX
import train_classical as tc
from train_classical import make_models, scores, time_split

warnings.filterwarnings("ignore")
TARGETS = {k: v for k, v in tc.TARGETS.items() if k != "target_precip_mm"}
SEQ_COLS = ["aqi", "temp_owm", "humidity_owm", "pressure", "wind_speed", "wind_u", "wind_v", "clouds", "uv_index", "precip_mm",
            "pm25", "pm10", "no2", "o3", "hour_sin", "hour_cos"]
LOOKBACK = 24

def sarimax_preds(df, base, tr, va):
    """24h-ahead forecast of the observed series at every validation origin (parameters fitted on training data only)."""
    y = df[base].astype(float).asfreq("h")
    fit = SARIMAX(y.iloc[:y.index.get_loc(tr.index[-1]) + 1], order=(1, 0, 1), seasonal_order=(1, 0, 0, 24), trend="c").fit(disp=False, maxiter=50)
    full = fit.apply(y)
    preds = np.array([full.get_prediction(start=i + 1, end=i + 24, dynamic=0).predicted_mean.iloc[-1] for i in y.index.get_indexer(va.index)])
    return preds, {"order": [1, 0, 1], "seasonal_order": [1, 0, 0, 24], "trend": "c", "params": {k: float(v) for k, v in fit.params.items()}}

class Net(nn.Module):
    def __init__(self, n_in, n_out, h=64):
        super().__init__(); self.lstm = nn.LSTM(n_in, h, batch_first=True); self.out = nn.Linear(h, n_out)
    def forward(self, x): return self.out(self.lstm(x)[0][:, -1])

def lstm_preds(df, tr, va, epochs=100, patience=10, seed=42):
    """One LSTM for all targets: last 24 hourly rows in, all 24h-ahead targets out."""
    torch.manual_seed(seed); np.random.seed(seed)
    X, Y, ntr, L = df[SEQ_COLS].to_numpy(float), df[list(TARGETS)].to_numpy(float), len(tr), LOOKBACK
    xm, xs, ym, ys = X[:ntr].mean(0), X[:ntr].std(0) + 1e-6, Y[:ntr].mean(0), Y[:ntr].std(0) + 1e-6
    Xn, Yn = (X - xm) / xs, (Y - ym) / ys
    seq = lambda pos: torch.tensor(np.stack([Xn[i - L + 1:i + 1] for i in pos]), dtype=torch.float32)
    tgt = lambda pos: torch.tensor(Yn[pos], dtype=torch.float32)
    tr_pos = np.arange(L - 1, ntr); cut = int(len(tr_pos) * 0.85)
    fit_pos, es_pos = tr_pos[:cut], tr_pos[cut + 24:]
    Xf, Yf, Xe, Ye = seq(fit_pos), tgt(fit_pos), seq(es_pos), tgt(es_pos)
    net = Net(len(SEQ_COLS), len(TARGETS)); opt = torch.optim.Adam(net.parameters(), lr=1e-3); loss_fn = nn.MSELoss()
    best, best_state, bad = np.inf, None, 0
    for ep in range(epochs):
        net.train(); perm = torch.randperm(len(Xf))
        for b in range(0, len(perm), 64):
            idx = perm[b:b + 64]; opt.zero_grad(); loss_fn(net(Xf[idx]), Yf[idx]).backward(); opt.step()
        net.eval()
        with torch.no_grad(): v = loss_fn(net(Xe), Ye).item()
        if v < best: best, bad, best_state = v, 0, {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience: break
    net.load_state_dict(best_state); net.eval()
    with torch.no_grad(): p = net(seq(df.index.get_indexer(va.index))).numpy() * ys + ym
    print(f"LSTM trained for {ep + 1} epochs, best early-stop loss {best:.4f}")
    bundle = {"state_dict": best_state, "x_mean": xm, "x_std": xs, "y_mean": ym, "y_std": ys, "seq_cols": SEQ_COLS, "targets": list(TARGETS), "lookback": L, "hidden": 64}
    return pd.DataFrame(p, index=va.index, columns=list(TARGETS)), bundle

def evaluate():
    df, feats = tc.load_dataset(); tr, va = time_split(df)
    assert (df.index.to_series().diff().dropna() == pd.Timedelta("1h")).all(), "gaps in hourly index: rerun backfill.py"
    print(f"rows {len(df)} | train {len(tr)} | validation {len(va)} ({va.index.min()} -> {va.index.max()}) | features {len(feats)}")
    t0 = time.time(); lstm, lstm_art = lstm_preds(df, tr, va); print(f"lstm done in {time.time() - t0:.0f}s")
    rows, arts = [], {}
    for tgt, base in TARGETS.items():
        t0 = time.time(); y = va[tgt]
        rows.append({"target": tgt, "model": "naive_24h", "family": "baseline", **scores(y, va[base])})
        sp, arts[(tgt, "sarimax")] = sarimax_preds(df, base, tr, va)
        rows.append({"target": tgt, "model": "sarimax", "family": "statistical", **scores(y, sp)})
        for name, m in make_models().items():
            m.fit(tr[feats], tr[tgt]); arts[(tgt, name)] = m; rows.append({"target": tgt, "model": name, "family": "classical_ml", **scores(y, m.predict(va[feats]))})
        arts[(tgt, "lstm")] = lstm_art
        rows.append({"target": tgt, "model": "lstm", "family": "deep_learning", **scores(y, lstm[tgt])})
        print(f"{tgt} done in {time.time() - t0:.0f}s")
    res = pd.DataFrame(rows); nrow = res[res["model"] == "naive_24h"].set_index("target")
    for k in ("rmse", "mae"):
        res[f"{k}_gain_vs_naive_%"] = ((1 - res[k] / res["target"].map(nrow[k])) * 100).replace([np.inf, -np.inf], np.nan)
    res = res.round(4); os.makedirs(tc.OUT, exist_ok=True); res.to_csv(f"{tc.OUT}/model_comparison.csv", index=False)
    print(res.to_string(index=False))
    cand = res[res["model"] != "naive_24h"]; best = cand.loc[cand.groupby("target")["rmse"].idxmin()].copy()
    best["naive_rmse"], best["naive_mae"] = best["target"].map(nrow["rmse"]), best["target"].map(nrow["mae"])
    best["beats_naive"] = best["rmse"] < best["naive_rmse"]
    best = best.rename(columns={"model": "best_trained_model", "family": "best_trained_family", "rmse_gain_vs_naive_%": "best_trained_gain_%"})
    # what is really used: the trained model only if it beats the simple guess on the same validation rows, otherwise the simple guess (gain 0)
    best["used_model"] = np.where(best["beats_naive"], best["best_trained_model"], "naive_24h")
    best["used_family"] = np.where(best["beats_naive"], best["best_trained_family"], "baseline")
    best["used_gain_%"] = np.where(best["beats_naive"], best["best_trained_gain_%"], 0.0)
    best["val_rows"] = len(va)
    best.to_csv(f"{tc.OUT}/best_models.csv", index=False)
    print("\nModel used per target (a trained model is used only if it beats the simple guess on the same validation rows):")
    print(best[["target", "best_trained_model", "best_trained_gain_%", "beats_naive", "used_model", "used_gain_%"]].to_string(index=False))
    ts = lambda x: float(pd.Timestamp(x).timestamp())
    info = {"val_rows": len(va), "val_start_ts": ts(va.index.min()), "val_end_ts": ts(va.index.max()), "train_end_ts": ts(tr.index.max())}
    return res, best, arts, feats, info, va

if __name__ == "__main__":
    evaluate()