"""Candidate generation (blocking).

Each record emits several keys (see normalize.make_keys), stored as uint64 hashes.  Two records become
a candidate pair when they share >= 1 key.  Keys are partitioned by country (the pipeline calls this
once per country; keys are also country-prefixed) so the approach is open-set with respect to country
labels.  Over-popular keys (stop-keys) are discarded, candidates are scored by a scale-invariant
IDF weight (log(N / block size)) and the top-K per (S1 entity, source) are kept.  The kept set is
exactly what the matcher scores, i.e. candidate_pairs.tsv.

Memory design: records are referenced by integer row index (`si` for S1, `oi` for S2/S3), S1 is
processed in small chunks, and every numeric column is stored in a compact dtype.
"""
import polars as pl
from config import Config


def key_table(df: pl.DataFrame, idx_name: str) -> pl.DataFrame:
    """[kh u64 key hash, kt (1 = address key), idx u32] with one row per distinct (key, record)."""
    t = (df.select(pl.int_range(pl.len(), dtype=pl.UInt32).alias(idx_name), pl.col("keys").alias("kh"), "kt")
           .explode(["kh", "kt"]).drop_nulls("kh"))
    return t.unique(["kh", idx_name])


def generate_candidates(s1: pl.DataFrame, others: pl.DataFrame, cfg: Config) -> pl.DataFrame:
    """s1 / others: normalised frames of ONE country.  Returns compact candidate table
    [si, oi, n_keys, n_addr, n_name, w, w_max, min_block, rank, src_s3]  (si/oi = row indices)."""
    if s1.height == 0 or others.height == 0:
        return pl.DataFrame()
    n_o = others.height
    cap = max(cfg.max_block_size, int(cfg.max_block_frac * n_o))   # scales with the universe size
    ko = key_table(others, "oi")
    ko = ko.join(ko.group_by("kh").len().rename({"len": "so"}), on="kh").filter(pl.col("so") <= cap)
    is_s3 = others["entity_id"].str.starts_with("S3").cast(pl.UInt8)
    out = []
    for i in range(0, s1.height, cfg.s1_chunk):
        chunk = s1.slice(i, cfg.s1_chunk)
        k1 = key_table(chunk, "si").with_columns(pl.col("si") + i)
        k1 = k1.join(k1.group_by("kh").len().rename({"len": "s1n"}), on="kh").filter(pl.col("s1n") <= cfg.max_s1_block_size)
        j = k1.select("kh", "si", "kt").join(ko.select("kh", "oi", "so"), on="kh")
        # scale-invariant IDF: the same key is equally informative at any sample size
        j = j.with_columns((n_o / pl.col("so").cast(pl.Float64)).log().alias("w"), pl.col("kt").alias("is_addr"))
        agg = j.group_by("si", "oi").agg(
            pl.len().alias("n_keys"), pl.col("is_addr").sum().alias("n_addr"),
            pl.col("w").sum().alias("w"), pl.col("w").max().alias("w_max"),
            (pl.col("so").min().cast(pl.Float64) / n_o).log10().alias("min_block"))
        agg = agg.with_columns(is_s3.gather(agg["oi"]).alias("src_s3"))
        K = cfg.top_k_per_source
        agg = (agg.sort(["si", "src_s3", "w"], descending=[False, False, True])
                  .with_columns(pl.int_range(pl.len()).over(["si", "src_s3"]).alias("rank"))
                  .with_columns(pl.col("w").sort(descending=True).over(["si", "src_s3"]).get(K - 1).alias("w_kth"))
                  # tie extension: in saturated lists (many look-alike records, e.g. templated names in one
                  # city) also keep ranks K..2K-1 whose blocking weight is within 10% of the K-th candidate
                  .filter((pl.col("rank") < K) | ((pl.col("rank") < 2 * K) & (pl.col("w") >= cfg.tie_ratio * pl.col("w_kth")))))
        out.append(agg.select(
            pl.col("si").cast(pl.UInt32), pl.col("oi").cast(pl.UInt32),
            pl.col("n_keys").cast(pl.Float32), pl.col("n_addr").cast(pl.Float32),
            (pl.col("n_keys") - pl.col("n_addr")).cast(pl.Float32).alias("n_name"),
            pl.col("w").cast(pl.Float32), pl.col("w_max").cast(pl.Float32), pl.col("min_block").cast(pl.Float32),
            pl.col("rank").cast(pl.Float32), pl.col("src_s3").cast(pl.Float32)))
    return pl.concat(out)


def blocking_recall(cands: pl.DataFrame, gt_codes: pl.DataFrame):
    """gt_codes: [si, oi] true pairs (row indices into the same frames). Returns recall of the candidate set."""
    hit = gt_codes.join(cands.select("si", "oi"), on=["si", "oi"], how="inner").height
    return hit / max(gt_codes.height, 1)
