"""End-to-end entity-resolution pipeline.

    python src/pipeline.py train   --train-dir dataset/train --model-dir models --frac 0.05
    python src/pipeline.py predict --test-dir dataset/test  --model-dir models --out-dir output

`train` draws a reproducible sample of S1 entities (plus their matches and a proportional share of
orphan S2/S3 records, so distractor density is realistic), runs blocking + feature extraction,
trains a LightGBM pair classifier on 80% of the S1 entities, tunes the decision threshold on the
other 20% for macro F0.5 and stores everything in --model-dir.

`predict` runs country by country (any country label works): normalise -> block -> features
-> classifier -> assignment + threshold, and writes
output/candidate_pairs.tsv and output/matching_results.tsv.  Peak memory is bounded by the batch size.
"""
import argparse, gc, json, os, shutil, sys, time
import numpy as np
import polars as pl

sys.path.insert(0, os.path.dirname(__file__))
from config import Config
from normalize import normalize_df, add_token_weights
from blocking import generate_candidates, blocking_recall
from features import featurize, FEATURES
from model import train_model, tune_threshold, assign, save, load, mat, THR_GRID
from evaluate import macro_f05
from data_io import read_tsv, gt_long, id_lists, write_tsv


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def candidates_by_country(s1n, on, cfg):
    """s1n/on must be sorted by country.  Returns candidates with GLOBAL row indices (si, oi)."""
    out = []
    for c in sorted(s1n["country"].unique().to_list()):       # open set of country labels
        s_lo = s1n["country"].search_sorted(c, side="left"); s_hi = s1n["country"].search_sorted(c, side="right")
        o_lo = on["country"].search_sorted(c, side="left"); o_hi = on["country"].search_sorted(c, side="right")
        if o_hi == o_lo:
            continue
        cc = generate_candidates(s1n.slice(s_lo, s_hi - s_lo), on.slice(o_lo, o_hi - o_lo), cfg)
        out.append(cc.with_columns(pl.col("si") + s_lo, pl.col("oi") + o_lo))
        log(f"  blocking {c}: S1={s_hi - s_lo:,} others={o_hi - o_lo:,} -> {cc.height:,} pairs")
    return pl.concat(out)


def weights_by_country(s1n, on):
    """IDF token weights are computed per country (frames sorted by country)."""
    a, b = [], []
    for c in sorted(s1n["country"].unique().to_list()):
        s_lo = s1n["country"].search_sorted(c, side="left"); s_hi = s1n["country"].search_sorted(c, side="right")
        o_lo = on["country"].search_sorted(c, side="left"); o_hi = on["country"].search_sorted(c, side="right")
        x, y = add_token_weights(s1n.slice(s_lo, s_hi - s_lo), on.slice(o_lo, o_hi - o_lo))
        a.append(x); b.append(y)
    return pl.concat(a), pl.concat(b)


# --------------------------------------------------------------------------- train
def cmd_train(a):
    cfg = Config()
    rd = lambda f: read_tsv(os.path.join(a.train_dir, f))
    gt = rd("train_ground_truth.tsv")
    samp = gt if a.frac >= 1 else gt.sample(fraction=a.frac, seed=cfg.seed)
    keep_s1 = samp["source1_entity_id"].to_list()
    glong_all = gt_long(gt)
    matched_all = set(glong_all["o_id"].to_list())
    keep_m = set(glong_all.filter(pl.col("s1_id").is_in(keep_s1))["o_id"].to_list())
    s1 = rd("train_source1.tsv").filter(pl.col("entity_id").is_in(keep_s1))
    parts = []
    for f in ("train_source2.tsv", "train_source3.tsv"):
        d = rd(f)
        orphans = d.filter(~d["entity_id"].is_in(list(matched_all)))
        orphans = orphans if a.frac >= 1 else orphans.sample(fraction=a.frac, seed=cfg.seed)
        parts.append(pl.concat([d.filter(pl.col("entity_id").is_in(list(keep_m))), orphans]))
        del d; gc.collect()
    oth = pl.concat(parts); del parts
    glong = glong_all.filter(pl.col("s1_id").is_in(keep_s1)); del glong_all, gt
    log(f"sample: S1={s1.height:,} others={oth.height:,} true pairs={glong.height:,}")
    s1n = normalize_df(s1.sort("country"), cfg.n_jobs); on = normalize_df(oth.sort("country"), cfg.n_jobs); del s1, oth
    # labels in row-index space
    gcode = (glong.join(s1n.select(pl.col("entity_id").alias("s1_id"), pl.int_range(pl.len(), dtype=pl.UInt32).alias("si")), on="s1_id")
                  .join(on.select(pl.col("entity_id").alias("o_id"), pl.int_range(pl.len(), dtype=pl.UInt32).alias("oi")), on="o_id")
                  .select("si", "oi"))
    c = candidates_by_country(s1n, on, cfg)
    rec = blocking_recall(c, gcode)
    log(f"blocking: {c.height:,} candidate pairs ({c.height / s1n.height:.1f}/S1), recall ceiling {rec:.4f}")
    s1n, on = s1n.drop("keys", "kt"), on.drop("keys", "kt"); gc.collect()
    s1n, on = weights_by_country(s1n, on)
    f = featurize(c, s1n, on, cfg.n_jobs).join(gcode.with_columns(pl.lit(1).alias("y")), on=["si", "oi"], how="left")
    f = f.with_columns(pl.col("y").fill_null(0)); del c, on; gc.collect()
    log(f"features done: {f.shape}")
    # 80/20 split by S1 entity (hash of the row index): 20% is held out to tune the threshold
    n1 = s1n.height
    val_si = (pl.DataFrame({"si": pl.int_range(n1, dtype=pl.UInt32, eager=True)})
                .filter(pl.col("si").hash(seed=cfg.seed + 1) % 5 == 0)["si"])
    val_mask = f["si"].is_in(val_si.implode()).to_numpy()
    model = train_model(f, cfg, train_mask=~val_mask)
    va = f.filter(pl.Series(val_mask)).with_columns(pl.Series("p", model.predict(mat(f.filter(pl.Series(val_mask)), FEATURES))))
    del f; gc.collect()
    gv = gcode.filter(pl.col("si").is_in(val_si.implode()))
    thr, fbest, curve = tune_threshold(va, val_si, gv, "p")
    per = macro_f05(val_si, assign(va, "p", thr).select("si", "oi"), gv, True)[1]
    metrics = dict(sample_s1=n1, blocking_recall=rec, val_entities=val_si.len(), threshold=thr, val_f05=fbest,
                   val_singleton_score=per.filter(pl.col("nt") == 0)["f"].mean(),
                   curve=[(float(t), float(x)) for t, x in curve])
    log("validation:", json.dumps({k: v for k, v in metrics.items() if k != "curve"}))
    save(model, thr, a.model_dir)
    json.dump(metrics, open(os.path.join(a.model_dir, "metrics.json"), "w"), indent=1)
    s1n["entity_id"].to_frame().write_csv(os.path.join(a.model_dir, "train_sample_ids.txt"))


# --------------------------------------------------------------------------- predict
def score_country(cands, s1n, on, model, cfg, batch=500_000):
    """Feature extraction + prediction in batches (bounded memory).  Returns [si, oi, p] for every candidate."""
    out = []
    for i in range(0, cands.height, batch):
        part = featurize(cands.slice(i, batch), s1n, on, cfg.n_jobs)
        out.append(part.select("si", "oi").with_columns(pl.Series("p", model.predict(mat(part, FEATURES)), dtype=pl.Float32)))
        del part; gc.collect()
    return pl.concat(out)


def cmd_predict(a):
    cfg = Config()
    if a.top_k:
        cfg.top_k_per_source = a.top_k
    model, thr = load(a.model_dir)
    thr = a.threshold if a.threshold is not None else thr
    rd = lambda f: read_tsv(os.path.join(a.test_dir, f))
    s1 = rd("test_source1.tsv")
    if a.only_countries:                                     # optional: restrict to some country labels
        s1 = s1.filter(pl.col("country").is_in(a.only_countries))
    if a.limit_s1:                                           # optional slice for smoke tests
        s1 = s1.head(a.limit_s1)
    countries = sorted(s1["country"].unique().to_list())      # open set: whatever labels the data has
    log(f"S1={s1.height:,}; countries={countries}; threshold={thr}")
    os.makedirs(a.out_dir, exist_ok=True)
    gt = gt_long(read_tsv(a.gt)) if a.gt else None
    calib, calib_n = {}, 0
    part_m, part_c, n_match = [], [], 0
    for c in countries:
        # one country at a time -> bounded memory (matches never cross countries)
        a1 = normalize_df(s1.filter(pl.col("country") == c), cfg.n_jobs)
        b1 = normalize_df(pl.concat([rd(f).filter(pl.col("country") == c) for f in ("test_source2.tsv", "test_source3.tsv")]), cfg.n_jobs)
        gc.collect()
        log(f"  {c}: S1={a1.height:,} others={b1.height:,} normalised")
        cands = generate_candidates(a1, b1, cfg) if b1.height else pl.DataFrame({"si": [], "oi": []}, schema={"si": pl.UInt32, "oi": pl.UInt32})
        log(f"  {c}: {cands.height:,} candidates; scoring")
        a1, b1 = a1.drop("keys", "kt"), b1.drop("keys", "kt")
        a1, b1 = add_token_weights(a1, b1)
        if cands.height:
            sc = score_country(cands, a1, b1, model, cfg)
            if gt is not None:      # optional labelled calibration slice: accumulate macro-F0.5 per threshold
                gc_ = (gt.filter(pl.col("s1_id").is_in(a1["entity_id"].implode()))
                         .join(a1.select(pl.col("entity_id").alias("s1_id"), pl.int_range(pl.len(), dtype=pl.UInt32).alias("si")), on="s1_id")
                         .join(b1.select(pl.col("entity_id").alias("o_id"), pl.int_range(pl.len(), dtype=pl.UInt32).alias("oi")), on="o_id", how="left")
                         .drop_nulls("oi").select("si", "oi"))
                for t in THR_GRID:
                    calib[t] = calib.get(t, 0.0) + macro_f05(list(range(a1.height)), assign(sc, "p", t).select("si", "oi"), gc_) * a1.height
                calib_n += a1.height
            match = assign(sc, "p", thr).select("si", "oi"); del sc
        else:
            match = cands.select("si", "oi")
        n_match += match.height
        for name, pairs, col, store in (("m", match, "matched_entity_ids", part_m), ("c", cands.select("si", "oi"), "candidate_entity_ids", part_c)):
            fn = os.path.join(a.out_dir, f"_part_{name}_{c}.tsv")
            write_tsv(id_lists(a1["entity_id"], b1["entity_id"], pairs, col), fn, header=False); store.append(fn)
        del cands, match, a1, b1; gc.collect()
    for name, col, parts in (("matching_results.tsv", "matched_entity_ids", part_m), ("candidate_pairs.tsv", "candidate_entity_ids", part_c)):
        with open(os.path.join(a.out_dir, name), "w", encoding="utf-8", newline="") as out:
            out.write(f"source1_entity_id\t{col}\n")
            for fn in parts:
                with open(fn, encoding="utf-8") as fh:
                    shutil.copyfileobj(fh, out)
                os.remove(fn)
    if gt is not None:
        curve = {t: v / calib_n for t, v in calib.items()}
        log("macro F0.5 by threshold on the labelled slice:", {t: round(v, 4) for t, v in curve.items()})
        log("best threshold on this slice:", max(curve, key=curve.get), " (rerun with --threshold to use it)")
    log(f"wrote {s1.height:,} rows; matched pairs {n_match:,} ({n_match / s1.height:.2f} per S1)")


def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    t = sp.add_parser("train"); t.add_argument("--train-dir", required=True); t.add_argument("--model-dir", required=True)
    t.add_argument("--frac", type=float, default=0.05, help="fraction of S1 entities (and proportional orphans) used")
    p = sp.add_parser("predict"); p.add_argument("--test-dir", required=True); p.add_argument("--model-dir", required=True)
    p.add_argument("--out-dir", required=True); p.add_argument("--threshold", type=float, default=None, help="override the stored threshold")
    p.add_argument("--limit-s1", type=int, default=0, help="debug: only the first N S1 entities")
    p.add_argument("--top-k", type=int, default=0, help="override candidates kept per S1 entity and source (default 25)")
    p.add_argument("--only-countries", nargs="*", default=None, help="debug: restrict S1 to these country labels")
    p.add_argument("--gt", default=None, help="optional ground-truth TSV for a labelled slice: prints macro F0.5 per threshold")
    a = ap.parse_args()
    {"train": cmd_train, "predict": cmd_predict}[a.cmd](a)


if __name__ == "__main__":
    main()
