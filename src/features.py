"""Pairwise similarity features (country-agnostic: no country / script specific columns).

Name features work on three views of the name so that typos, domain-style names
("thconcord.com"), word reordering and cross-script variants (Tamil/Devanagari vs Latin) are
all covered:  core tokens, squashed string, vowel-free skeleton.
Address features compare numbers and alpha tokens separately (numbers are noisy but very
discriminative) plus whole-string fuzzy scores.
"""
from parallel import get_pool
import numpy as np
import polars as pl
from rapidfuzz import fuzz
from rapidfuzz.distance import JaroWinkler, Levenshtein

from normalize import skeleton

NAME_F = ["nm_ratio", "nm_tsort", "nm_tset", "nm_partial", "nm_jw", "nm_sq_lev", "nm_sq_partial",
          "nm_skel_ratio", "nm_skel_partial", "nm_tok_jacc", "nm_tok_pref", "nm_first_ratio",
          "nm_len1", "nm_len2", "nm_lendiff", "nm_equal", "nm_contains", "nm_ntok1", "nm_ntok2"]
ADDR_F = ["ad_empty1", "ad_empty2", "ad_ratio", "ad_tset", "ad_tsort", "ad_partial", "ad_skel",
          "num_jacc", "num_first_eq", "num_overlap", "num_conflict", "num_cnt1", "num_cnt2",
          "al_jacc", "al_pref", "al_long_overlap", "ad_len_diff", "short_overlap"]
WEIGHT_F = ["nm_wcov1", "nm_wcov2", "nm_wmiss1", "nm_wmiss2", "nm_wshared",
            "ad_wcov1", "ad_wcov2", "ad_wmiss1", "ad_wmiss2", "ad_wshared"]
BLOCK_F = ["n_keys", "n_addr", "n_name", "w", "w_max", "min_block", "rank", "src_s3"]
FEATURES = NAME_F + ADDR_F + WEIGHT_F + BLOCK_F


def _jacc(a, b):
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)


def _wcov(t1, w1, t2, w2):
    """IDF-weighted token coverage with typo-tolerant matching (equal, or ratio >= 80 for tokens >= 4 chars).
    Returns (coverage of side 1, coverage of side 2, max weight left unmatched on side 1 / 2, matched weight)."""
    if not t1 or not t2:
        return -1.0, -1.0, -1.0, -1.0, 0.0
    w1 = [float(x) if x else 0.0 for x in w1] if len(w1) == len(t1) else [50.0] * len(t1)
    w2 = [float(x) if x else 0.0 for x in w2] if len(w2) == len(t2) else [50.0] * len(t2)
    m1 = [False] * len(t1); m2 = [False] * len(t2)
    for i, a in enumerate(t1):
        for j, b in enumerate(t2):
            if a == b or (len(a) >= 4 and len(b) >= 4 and fuzz.ratio(a, b) >= 80):
                m1[i] = True; m2[j] = True
    s1, s2 = sum(w1) or 1.0, sum(w2) or 1.0
    c1 = sum(w for w, m in zip(w1, m1) if m) / s1
    c2 = sum(w for w, m in zip(w2, m2) if m) / s2
    x1 = max([w for w, m in zip(w1, m1) if not m], default=0.0)
    x2 = max([w for w, m in zip(w2, m2) if not m], default=0.0)
    return c1, c2, x1, x2, sum(w for w, m in zip(w1, m1) if m)


def pair_features(r):
    (nc1, sq1, sk1, ad1, nu1, al1, nw1, aw1, nc2, sq2, sk2, ad2, nu2, al2, nw2, aw2) = r
    f = []
    t1, t2 = nc1.split(), nc2.split()
    s1_, s2_ = set(t1), set(t2)
    # ---- name ----
    f += [fuzz.ratio(nc1, nc2), fuzz.token_sort_ratio(nc1, nc2), fuzz.token_set_ratio(nc1, nc2),
          fuzz.partial_ratio(nc1, nc2) if min(len(nc1), len(nc2)) > 2 else 0.0,
          JaroWinkler.normalized_similarity(nc1, nc2) * 100,
          Levenshtein.normalized_similarity(sq1, sq2) * 100,
          fuzz.partial_ratio(sq1, sq2) if min(len(sq1), len(sq2)) > 2 else 0.0,
          fuzz.ratio(sk1, sk2), fuzz.partial_ratio(sk1, sk2) if min(len(sk1), len(sk2)) > 2 else 0.0,
          _jacc(s1_, s2_)]
    p1, p2 = {t[:4] for t in t1}, {t[:4] for t in t2}
    f += [len(p1 & p2) / max(len(p1), len(p2), 1),
          fuzz.ratio(t1[0], t2[0]) if t1 and t2 else 0.0,
          len(sq1), len(sq2), abs(len(sq1) - len(sq2)), float(sq1 == sq2),
          float(bool(sq1) and bool(sq2) and (sq1 in sq2 or sq2 in sq1)), len(t1), len(t2)]
    # ---- address ----
    e1, e2 = float(not ad1), float(not ad2)
    n1, n2 = nu1.split(), nu2.split()
    sn1, sn2 = set(n1), set(n2)
    a1, a2 = al1.split(), al2.split()
    sa1, sa2 = set(a1), set(a2)
    both = bool(ad1) and bool(ad2)
    f += [e1, e2,
          fuzz.ratio(ad1, ad2) if both else -1.0, fuzz.token_set_ratio(ad1, ad2) if both else -1.0,
          fuzz.token_sort_ratio(ad1, ad2) if both else -1.0,
          fuzz.partial_ratio(ad1, ad2) if both and min(len(ad1), len(ad2)) > 2 else -1.0,
          fuzz.ratio(skeleton(al1.replace(" ", "")), skeleton(al2.replace(" ", ""))) if both else -1.0,
          _jacc(sn1, sn2) if both else -1.0,
          float(bool(n1) and bool(n2) and n1[0] == n2[0]) if both else -1.0,
          float(len(sn1 & sn2) > 0) if both else -1.0,
          float(bool(sn1) and bool(sn2) and not (sn1 & sn2)) if both else -1.0,
          len(n1), len(n2),
          _jacc(sa1, sa2) if both else -1.0]
    pa1, pa2 = {t[:4] for t in a1 if len(t) >= 3}, {t[:4] for t in a2 if len(t) >= 3}
    la1, la2 = {t for t in a1 if len(t) >= 5}, {t for t in a2 if len(t) >= 5}
    f += [len(pa1 & pa2) / max(len(pa1), len(pa2), 1) if both else -1.0,
          len(la1 & la2) if both else -1.0, abs(len(ad1) - len(ad2)) if both else -1.0,
          float(len({t for t in a1 if len(t) <= 3} & {t for t in a2 if len(t) <= 3}) > 0) if both else -1.0]
    a1_, a2_ = al1.split(), al2.split()
    f += list(_wcov(t1, nw1.split(), t2, nw2.split()))
    f += list(_wcov(a1_, aw1.split(), a2_, aw2.split())) if both else [-1.0] * 5
    return f


def _work(rows):
    return [pair_features(r) for r in rows]


def _featurize_batch(pairs, s1n, on, cols, n_jobs):
    si, oi = pairs["si"], pairs["oi"]
    lists = [s1n[c].gather(si).fill_null("").to_list() for c in cols] + \
            [on[c].gather(oi).fill_null("").to_list() for c in cols]
    rows = list(zip(*lists))
    chunks = [rows[i:i + 10000] for i in range(0, len(rows), 10000)]
    if n_jobs > 1 and len(chunks) > 1:
        res = get_pool(n_jobs).map(_work, chunks)
    else:
        res = [_work(c) for c in chunks]
    return np.array([x for part in res for x in part], dtype=np.float32).reshape(len(rows), len(NAME_F) + len(ADDR_F) + len(WEIGHT_F))


def featurize(pairs: pl.DataFrame, s1n: pl.DataFrame, on: pl.DataFrame, n_jobs=2, batch=100_000) -> pl.DataFrame:
    """pairs: candidate table with row indices [si, oi, ...] into s1n / on.  Returns pairs plus the
    FEATURES columns (float32).  Processed in batches so peak memory is bounded."""
    cols = ["name_core", "name_sq", "name_skel", "addr", "addr_nums", "addr_alpha", "name_w", "addr_w"]
    mats = [_featurize_batch(pairs.slice(i, batch), s1n, on, cols, n_jobs) for i in range(0, pairs.height, batch)]
    mat = np.vstack(mats) if mats else np.zeros((0, len(NAME_F) + len(ADDR_F) + len(WEIGHT_F)), np.float32)
    return pairs.with_columns([pl.Series(nm, mat[:, k]) for k, nm in enumerate(NAME_F + ADDR_F + WEIGHT_F)])
