"""Challenge metric: macro-averaged per-entity F0.5, singletons included."""
import polars as pl


def macro_f05(sis, pred: pl.DataFrame, gt: pl.DataFrame, return_per_entity=False):
    """sis: all evaluated S1 keys. pred, gt: [si, oi] long tables (row-index codes or any consistent keys)."""
    base = pl.DataFrame({"si": sis})
    npred = pred.group_by("si").len().rename({"len": "np"})
    ntrue = gt.group_by("si").len().rename({"len": "nt"})
    tp = pred.join(gt, on=["si", "oi"], how="inner").group_by("si").len().rename({"len": "tp"})
    d = (base.join(npred, on="si", how="left").join(ntrue, on="si", how="left")
             .join(tp, on="si", how="left").fill_null(0))
    p = pl.when(pl.col("np") > 0).then(pl.col("tp") / pl.col("np")).otherwise(0.0)
    r = pl.when(pl.col("nt") > 0).then(pl.col("tp") / pl.col("nt")).otherwise(0.0)
    f = (pl.when((pl.col("nt") == 0) & (pl.col("np") == 0)).then(1.0)
           .when((pl.col("nt") == 0) | (pl.col("np") == 0)).then(0.0)
           .when(pl.col("tp") == 0).then(0.0)
           .otherwise(1.25 * p * r / (0.25 * p + r)))
    d = d.with_columns(f.alias("f"))
    return (d["f"].mean(), d) if return_per_entity else d["f"].mean()
