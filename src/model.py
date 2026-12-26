"""LightGBM pair classifier + precision-oriented decision rule.

Model: gradient-boosted trees on string-similarity + blocking features (country-agnostic).
Decision: (1) assignment constraint -- ground truth shows each S2/S3 record matches at most one S1
entity, so every record is assigned only to its highest-scoring S1 candidate; (2) a probability
threshold tuned for macro F0.5 (singletons count: an entity with no pair above the threshold is
predicted as a singleton).

Design note (negative result, see Documentation): a second stage with list-context / competition
features (how many S1 entities claim a record, p-rank within the S1's list) improved validation
F0.5 at equal data density (+0.004) but collapsed on a 3x denser universe (US: 0.97 -> <0.7),
because those features depend on how many S1 entities share the universe.  It was removed; the
assignment constraint captures the useful part of the competition signal in a density-robust way.
"""
import json
import os
import numpy as np
import polars as pl
import lightgbm as lgb
from features import FEATURES
from config import Config


def mat(df, cols):
    """float32 design matrix (half the memory of float64; LightGBM bins values anyway)."""
    return df.select(cols).cast(pl.Float32).to_numpy()


def train_model(df: pl.DataFrame, cfg: Config, train_mask=None):
    """df: candidate pairs with FEATURES and label y; fit on train_mask rows (all if None)."""
    tm = np.ones(len(df), bool) if train_mask is None else np.asarray(train_mask)
    X = mat(df, FEATURES)[tm]
    y = df["y"].to_numpy()[tm]
    return lgb.train(cfg.lgb_params, lgb.Dataset(X, y, free_raw_data=True), num_boost_round=cfg.num_boost_round)


def assign(df: pl.DataFrame, p_col: str, thr: float) -> pl.DataFrame:
    """Each other-record goes to its highest-scoring S1 entity only; keep pairs with p >= thr."""
    best = df.sort(p_col, descending=True).unique("oi", keep="first", maintain_order=True)
    return best.filter(pl.col(p_col) >= thr).select("si", "oi", p_col)


THR_GRID = [round(x, 2) for x in np.arange(0.30, 0.96, 0.05)]


def tune_threshold(df, s1_keys, gt, p_col="p", grid=None):
    """Sweep the decision threshold; returns (best threshold, best macro F0.5, curve)."""
    from evaluate import macro_f05
    best, curve = (-1, 0.5), []
    for t in (grid or THR_GRID):
        f = macro_f05(s1_keys, assign(df, p_col, t).select("si", "oi"), gt)
        curve.append((t, f))
        if f > best[0]:
            best = (f, t)
    return best[1], best[0], curve


def save(model, thr, path, extra=None):
    os.makedirs(path, exist_ok=True)
    model.save_model(f"{path}/model.txt")
    json.dump({"threshold": thr, **(extra or {})}, open(f"{path}/decision.json", "w"))


def load(path):
    return lgb.Booster(model_file=f"{path}/model.txt"), json.load(open(f"{path}/decision.json"))["threshold"]
