"""Record normalisation and blocking-key generation.

All rules are static string rules (abbreviation tables, legal-suffix list); there is no
external lookup, geocoding or API use.  Scripts other than Latin (Tamil, Devanagari ...)
are romanised with `unidecode` (a local, offline library) so that a native-script name
and its Latin reference can be compared through a vowel-free "skeleton".
"""
import re
import numpy as np
from parallel import get_pool
import polars as pl
from unidecode import unidecode

# --- legal forms / noise words removed from the *core* business name (multi-country) ---
LEGAL = {
    "inc", "incorporated", "corp", "corporation", "co", "company", "llc", "llp", "ltd", "limited",
    "pvt", "private", "pt", "lp", "plc", "pc", "pllc", "the", "and", "sa", "sas", "sarl", "eurl",
    "sasu", "snc", "scp", "sci", "gmbh", "ag", "ltda", "opc", "ll", "dba", "of",
}
# --- address abbreviations: map long forms to canonical short forms (applied to both sides) ---
ADDR_MAP = {
    "street": "st", "str": "st", "saint": "st", "road": "rd", "avenue": "ave", "av": "ave",
    "boulevard": "blvd", "bd": "blvd", "bvd": "blvd", "drive": "dr", "lane": "ln", "court": "ct",
    "circle": "cir", "parkway": "pkwy", "place": "pl", "terrace": "ter", "terr": "ter",
    "highway": "hwy", "mount": "mt", "fort": "ft", "apartment": "apt", "suite": "ste",
    "floor": "fl", "north": "n", "south": "s", "east": "e", "west": "w", "cove": "cv",
    "square": "sq", "trail": "trl", "way": "way", "nagar": "ngr", "near": "nr", "opposite": "opp",
    "impasse": "imp", "chemin": "chem", "route": "rte", "rue": "rue", "bis": "bis",
}
STATES = {  # US state / Indian state full name -> 2-3 letter code (static normalisation table)
    "alabama": "al", "alaska": "ak", "arizona": "az", "arkansas": "ar", "california": "ca", "colorado": "co",
    "connecticut": "ct", "delaware": "de", "florida": "fl", "georgia": "ga", "hawaii": "hi", "idaho": "id",
    "illinois": "il", "indiana": "in", "iowa": "ia", "kansas": "ks", "kentucky": "ky", "louisiana": "la",
    "maine": "me", "maryland": "md", "massachusetts": "ma", "michigan": "mi", "minnesota": "mn",
    "mississippi": "ms", "missouri": "mo", "montana": "mt", "nebraska": "ne", "nevada": "nv",
    "new hampshire": "nh", "new jersey": "nj", "new mexico": "nm", "new york": "ny", "north carolina": "nc",
    "north dakota": "nd", "ohio": "oh", "oklahoma": "ok", "oregon": "or", "pennsylvania": "pa",
    "rhode island": "ri", "south carolina": "sc", "south dakota": "sd", "tennessee": "tn", "texas": "tx",
    "utah": "ut", "vermont": "vt", "virginia": "va", "washington": "wa", "west virginia": "wv",
    "wisconsin": "wi", "wyoming": "wy", "district of columbia": "dc",
    "andhra pradesh": "ap", "arunachal pradesh": "ar", "assam": "as", "bihar": "br", "chhattisgarh": "cg",
    "goa": "ga", "gujarat": "gj", "haryana": "hr", "himachal pradesh": "hp", "jharkhand": "jh",
    "karnataka": "ka", "kerala": "kl", "madhya pradesh": "mp", "maharashtra": "mh", "manipur": "mn",
    "meghalaya": "ml", "mizoram": "mz", "nagaland": "nl", "odisha": "od", "punjab": "pb",
    "rajasthan": "rj", "sikkim": "sk", "tamil nadu": "tn", "telangana": "ts", "tripura": "tr",
    "uttar pradesh": "up", "uttarakhand": "uk", "west bengal": "wb", "delhi": "dl",
}
_STATE_RE = re.compile(r"\b(" + "|".join(sorted(map(re.escape, STATES), key=len, reverse=True)) + r")\b")
_ORD = re.compile(r"(?<=\d)(st|nd|rd|th)\b")
_NONALNUM = re.compile(r"[^a-z0-9]+")
_TOK = re.compile(r"[a-z]+|\d+")


def to_ascii(s):
    """Lower-case ASCII romanisation (handles accents and native scripts)."""
    if not s:
        return ""
    return unidecode(s).lower()


def skeleton(s):
    """Vowel-free phonetic skeleton; makes romanised native-script text comparable to Latin text."""
    s = s.replace("ph", "f").replace("ck", "k").replace("q", "k").replace("x", "ks")
    s = s.replace("v", "w").replace("z", "s").replace("c", "k").replace("j", "g")
    s = re.sub(r"[aeiouhyw]", "", s)
    return re.sub(r"(.)\1+", r"\1", s)


def norm_name(name):
    """Return (core_tokens, squashed_core, skeleton_of_squashed, full_normalised)."""
    t = to_ascii(name).replace("&", " and ")
    t = re.sub(r"\.(com|net|org|in|fr|co|biz|info)\b", " ", t)   # domain-style names
    full = " ".join(_TOK.findall(t))
    toks = [x for x in _TOK.findall(t) if x not in LEGAL]
    core = " ".join(toks) if toks else full
    sq = core.replace(" ", "")
    return core, sq, skeleton(sq), full


def norm_addr(addr):
    """Return (normalised address string, list of numeric tokens, list of alpha tokens)."""
    if not addr or addr.strip().lower() in ("null", "none", "nan"):
        return "", [], []
    a = to_ascii(addr)
    a = _STATE_RE.sub(lambda m: STATES[m.group(1)], a)
    a = _ORD.sub("", a)                                    # 45th / 45ND -> 45
    toks = _TOK.findall(a)
    toks = [ADDR_MAP.get(x, x) for x in toks]
    toks = [str(int(x)) if x.isdigit() else x for x in toks]   # 0684 -> 684
    nums = [x for x in toks if x.isdigit() and len(x) <= 6 and x != "0"]
    alpha = [x for x in toks if x.isalpha()]
    return " ".join(toks), nums, alpha


_STOP_A = {"nr", "opp", "ste", "apt", "fl", "po", "box", "null", "no", "ph", "near", "the", "of", "and", "pmb", "unit"}


def make_keys(country, core, sq, skel, nums, alpha):
    """Blocking keys.  Every key is prefixed with the country (hard partition, open-set label).

    AN: (house number, 4-char prefix of a long address token)   - tolerant to typos / reordering
    AA: (two long address tokens)                               - number-free, survives noisy numbers
    NS/NK/NT: squashed-name prefix / vowel-free skeleton / long name tokens (domain names, scripts)
    NN: (house number, name token prefix or skeleton)           - selective compound keys
    """
    keys = []
    c = (country or "").lower()
    big = sorted({a for a in alpha if len(a) >= 4 and a not in _STOP_A}, key=lambda x: (-len(x), x))[:4]
    prefs = sorted({a[:4] for a in big})
    for n in nums[:2]:
        for p in prefs[:3]:
            keys.append(f"{c}|AN|{n}|{p}")
    for i in range(min(len(prefs), 3)):
        for j in range(i + 1, min(len(prefs), 3)):
            keys.append(f"{c}|AA|{prefs[i]}|{prefs[j]}")
    if len(prefs) == 1:
        keys.append(f"{c}|A1|{prefs[0]}")
    if len(sq) >= 4:
        keys.append(f"{c}|NS|{sq[:6]}")
    if len(skel) >= 3:
        keys.append(f"{c}|NK|{skel[:5]}")
    ntoks = sorted({t[:5] for t in core.split() if len(t) >= 5})[:3]
    for t in ntoks:
        keys.append(f"{c}|NT|{t}")
    for n in nums[:2]:
        for t in sorted({t[:4] for t in core.split() if len(t) >= 4})[:2]:
            keys.append(f"{c}|NN|{n}|{t}")
        if len(skel) >= 3:
            keys.append(f"{c}|NQ|{n}|{skel[:4]}")
    return keys


def normalize_row(args):
    eid, name, addr, country = args
    core, sq, skel, full = norm_name(name)
    an, nums, alpha = norm_addr(addr)
    return (eid, country or "", core, sq, skel, full, an, " ".join(nums), " ".join(alpha),
            make_keys(country, core, sq, skel, nums, alpha))


SCHEMA = ["entity_id", "country", "name_core", "name_sq", "name_skel", "name_full",
          "addr", "addr_nums", "addr_alpha", "keys"]


_ADDR_KT = {"AN", "AA", "A1"}


def _chunk_frame(rows):
    out = [normalize_row(r) for r in rows]
    cols = list(zip(*out))
    data = {k: list(v) for k, v in zip(SCHEMA, cols)}
    kt = [[1 if k.split("|")[1] in _ADDR_KT else 0 for k in ks] for ks in data["keys"]]
    return data, kt


def _chunk_job(rows):
    data, kt = _chunk_frame(rows)
    df = pl.DataFrame(data, schema={**{k: pl.Utf8 for k in SCHEMA[:-1]}, "keys": pl.List(pl.Utf8)})
    df = df.with_columns(pl.Series("kt", kt, dtype=pl.List(pl.Int8)))
    # keys -> uint64 hashes (8 bytes instead of ~30): deterministic across processes (polars hash, fixed seed)
    return df.with_columns(pl.col("keys").list.eval(pl.element().hash(seed=1)).alias("keys"))


def normalize_df(df: pl.DataFrame, n_jobs: int = 2, chunk: int = 100_000) -> pl.DataFrame:
    """Normalise a raw source frame (entity_id, business_name, business_address, country).
    Processed in chunks so that Python-object memory stays bounded for 10M-row inputs."""
    ids, nm, ad, ct = (df[c] for c in ("entity_id", "business_name", "business_address", "country"))
    parts = []
    jobs = lambda: (list(zip(ids.slice(i, chunk).to_list(), nm.slice(i, chunk).to_list(),
                             ad.slice(i, chunk).to_list(), ct.slice(i, chunk).to_list()))
                    for i in range(0, df.height, chunk))
    if n_jobs > 1 and df.height > 2 * chunk:
        for r in get_pool(n_jobs).imap(_chunk_job, jobs(), chunksize=1):
            parts.append(r)
    else:
        parts = [_chunk_job(j) for j in jobs()]
    return pl.concat(parts) if parts else pl.DataFrame()


def add_token_weights(s1n: pl.DataFrame, on: pl.DataFrame):
    """Token informativeness weights for ONE country's frames (S1 and S2/S3 together form the corpus).

    weight(token) = round(100 * log(N / df) / log(N)) in [0, 100]: a city name shared by thousands of
    records is ~uninformative, a street name is not.  Being a ratio of logs it is stable between a
    5% sample and the full data.  Adds `name_w` / `addr_w`: space separated ints aligned with the tokens
    of `name_core` / `addr_alpha`.  No external data: statistics come from the records being matched.
    """
    out = []
    n_total = s1n.height + on.height
    for src_col, w_col in (("name_core", "name_w"), ("addr_alpha", "addr_w")):
        both = pl.concat([f.select(pl.col(src_col).str.split(" ").list.eval(pl.element().filter(pl.element() != "")).alias("t")) for f in (s1n, on)])
        df = (both.explode("t").drop_nulls("t").group_by("t").len()
                  .with_columns((100 * (n_total / pl.col("len")).log() / max(float(np.log(max(n_total, 3))), 1e-9)).round().cast(pl.Int32).alias("w"))
                  .select("t", "w"))
        for f_i, f in enumerate((s1n, on)):
            tok = (f.select(pl.int_range(pl.len(), dtype=pl.UInt32).alias("i"),
                            pl.col(src_col).str.split(" ").list.eval(pl.element().filter(pl.element() != "")).alias("t"))
                     .explode("t").drop_nulls("t"))
            tok = tok.join(df, on="t", how="left", maintain_order="left")
            agg = (tok.group_by("i", maintain_order=True).agg(pl.col("w").cast(pl.Utf8).str.join(" ").alias(w_col)))
            full = pl.DataFrame({"i": pl.int_range(f.height, dtype=pl.UInt32, eager=True)}).join(agg, on="i", how="left").with_columns(pl.col(w_col).fill_null(""))
            out.append((f_i, w_col, full[w_col]))
    s1w = s1n.with_columns([s for f_i, c, s in out if f_i == 0])
    onw = on.with_columns([s for f_i, c, s in out if f_i == 1])
    return s1w, onw
