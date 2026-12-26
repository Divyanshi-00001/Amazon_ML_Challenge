"""Reading TSVs (tab separated, no quoting) and writing submission files."""
import polars as pl


def read_tsv(path) -> pl.DataFrame:
    # quote_char=None: addresses/names may contain quotes; infer_schema=False keeps ids as strings
    return pl.read_csv(path, separator="\t", quote_char=None, infer_schema=False)


def gt_long(gt: pl.DataFrame) -> pl.DataFrame:
    """train_ground_truth -> one row per (s1_id, o_id)."""
    return (gt.with_columns(pl.col("matched_entity_ids").fill_null("").str.split(","))
              .explode("matched_entity_ids")
              .filter(pl.col("matched_entity_ids").is_not_null() & (pl.col("matched_entity_ids") != ""))
              .rename({"source1_entity_id": "s1_id", "matched_entity_ids": "o_id"}))


def id_lists(s1_ids: pl.Series, o_ids: pl.Series, pairs: pl.DataFrame, col: str) -> pl.DataFrame:
    """pairs [si, oi] (row indices) -> one row per S1 id with the comma-joined, sorted, de-duplicated ids
    of its S2/S3 records (empty string when there are none)."""
    p = pairs.select(s1_ids.gather(pairs["si"]).alias("source1_entity_id"), o_ids.gather(pairs["oi"]).alias("o"))
    g = p.group_by("source1_entity_id").agg(pl.col("o").unique().sort().str.join(",").alias(col))
    return (pl.DataFrame({"source1_entity_id": s1_ids}).join(g, on="source1_entity_id", how="left")
              .with_columns(pl.col(col).fill_null("")))


def write_tsv(df: pl.DataFrame, path, header=True):
    df.write_csv(path, separator="\t", quote_style="never", include_header=header)
