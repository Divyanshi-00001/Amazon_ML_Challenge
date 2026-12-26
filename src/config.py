"""Central configuration for the entity-resolution pipeline.

Nothing here is country specific: `country` is only used as a hard blocking
partition (matches never cross countries in the training data), never as a
model feature, so unseen countries (France) flow through unchanged.
"""
from dataclasses import dataclass


@dataclass
class Config:
    # ---- blocking ----
    max_block_size: int = 400        # minimum cap: drop keys shared by more than max(this, frac*N) S2/S3 records
    max_block_frac: float = 1.2e-3   # ... where N = number of S2/S3 records in the country
    max_s1_block_size: int = 50      # drop keys shared by too many S1 records (generic keys)
    top_k_per_source: int = 25       # candidates kept per S1 entity and per source (S2 / S3)
    tie_ratio: float = 0.9           # keep ranks K..2K-1 whose weight >= tie_ratio * weight of the K-th
    s1_chunk: int = 5_000            # S1 entities per blocking chunk (bounds the intermediate join size)
    # ---- matching model ----
    seed: int = 7
    n_jobs: int = 2
    lgb_params: dict = None
    # ---- decision ----
    threshold: float = 0.5           # overwritten by validation sweep (stored in model dir)

    def __post_init__(self):
        if self.lgb_params is None:
            self.lgb_params = dict(
                objective="binary", learning_rate=0.08, num_leaves=63,
                min_data_in_leaf=50, feature_fraction=0.8, bagging_fraction=0.8,
                bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=self.seed,
                num_threads=self.n_jobs,
            )
        self.num_boost_round = 400
