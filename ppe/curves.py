"""Learning-curve analysis from an Ultralytics `results.csv` (one row per epoch)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

LOSSES = ("box_loss", "cls_loss", "dfl_loss")


def load_results(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    return df


def summarize_curves(df: pd.DataFrame, map_col: str = "metrics/mAP50-95(B)") -> dict:
    """Best epoch, and an overfitting signal.

    Overfitting shows up as validation loss rising after its minimum while training loss
    keeps falling. We report, for the summed val loss: the epoch of its minimum, how much
    it has risen by the last epoch (absolute and %), and whether train loss was still
    decreasing over the same span.
    """
    tr = sum(df[f"train/{l}"] for l in LOSSES if f"train/{l}" in df)
    va = sum(df[f"val/{l}"] for l in LOSSES if f"val/{l}" in df)
    epochs = df["epoch"].tolist()
    i_best_map = int(df[map_col].idxmax())
    i_min_val = int(va.idxmin())
    last = len(df) - 1
    rise = float(va.iloc[last] - va.iloc[i_min_val])
    train_drop = float(tr.iloc[i_min_val] - tr.iloc[last])
    return {
        "epochs_run": len(df),
        "best_epoch_by_map50_95": int(epochs[i_best_map]),
        "best_map50_95_val": round(float(df[map_col].iloc[i_best_map]), 4),
        "best_map50_val": round(float(df["metrics/mAP50(B)"].iloc[i_best_map]), 4),
        "val_loss_min_epoch": int(epochs[i_min_val]),
        "val_loss_rise_after_min": round(rise, 4),
        "val_loss_rise_pct": round(100 * rise / float(va.iloc[i_min_val]), 2) if va.iloc[i_min_val] else 0.0,
        "train_loss_drop_after_val_min": round(train_drop, 4),
        "final_train_val_gap": round(float(va.iloc[last] - tr.iloc[last]), 4),
        "overfitting_signal": bool(rise > 0.02 * float(va.iloc[i_min_val]) and train_drop > 0),
    }


def plot_curves(runs: dict[str, pd.DataFrame], out: str | Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for name, df in runs.items():
        tr = sum(df[f"train/{l}"] for l in LOSSES if f"train/{l}" in df)
        va = sum(df[f"val/{l}"] for l in LOSSES if f"val/{l}" in df)
        line, = ax[0].plot(df["epoch"], va, label=f"{name} (val)")
        ax[0].plot(df["epoch"], tr, ls="--", color=line.get_color(), alpha=0.6, label=f"{name} (train)")
        ax[1].plot(df["epoch"], df["metrics/mAP50-95(B)"], color=line.get_color(), label=name)
    ax[0].set(title="Loss (box + cls + dfl): solid = val, dashed = train", xlabel="epoch", ylabel="loss")
    ax[1].set(title="Validation mAP50-95", xlabel="epoch", ylabel="mAP50-95")
    for a in ax:
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
