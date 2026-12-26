"""A single, lazily created *spawn* process pool shared by normalisation and feature extraction.

`fork`-based pools copy the (multi-GB) parent on first touch of every page (Python refcounts), which
doubles memory per worker on big inputs.  Spawned workers start empty and only receive the chunks
they work on.
"""
import atexit
import multiprocessing as mp

_pool = None


def get_pool(n_jobs: int):
    global _pool
    if _pool is None:
        _pool = mp.get_context("spawn").Pool(n_jobs)
        atexit.register(_pool.terminate)
    return _pool
