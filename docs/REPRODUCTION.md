# Reproduction guide

This regenerates `output/matching_results.tsv` and `output/candidate_pairs.tsv` from the challenge data, on a CPU-only machine.

## 1. Environment

- Python 3.10 or newer. The full run was done on the team's laptop, with no GPU.
- Plan for a few hours for the full test set: it took 5 h 27 min on the team's laptop.
- The code is built to use bounded memory (one country at a time, S1 in chunks of 5,000, float32 matrices). On a smaller 2-core test machine it stayed under about 4 GB per country on a smaller slice. Reduce `s1_chunk` in `src/config.py` if your machine runs out of memory.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

On Anaconda, a fresh environment avoids version warnings from unrelated packages:

```bash
conda create -n er python=3.11 -y
conda activate er
pip install -r requirements.txt
```

## 2. Data layout

Put the challenge files under `data/` (relative to the repository root):

```
data/dataset/train/train_source1.tsv
data/dataset/train/train_source2.tsv
data/dataset/train/train_source3.tsv
data/dataset/train/train_ground_truth.tsv
data/dataset/test/test_source1.tsv
data/dataset/test/test_source2.tsv
data/dataset/test/test_source3.tsv
data/utils/validate_submission.py        # the official validator (optional but recommended)
```

The data files are not in this repository. If you download them from a Git repository that uses Git LFS, make sure you got the real files and not 130-byte pointer files.

## 3. Train (optional: a trained model is in `models/`)

```bash
python src/pipeline.py train --train-dir data/dataset/train --model-dir models --frac 0.05
```

- Takes about 10 minutes on 2 cores, with a peak of about 5 GB RAM.
- Prints blocking recall and validation macro F0.5, and writes `models/model.txt` and `models/metrics.json` (including the threshold curve).
- `--frac 1.0` trains on everything but needs a much larger machine.
- The threshold used for prediction is stored in `models/decision.json` (currently 0.8).

## 4. Predict

Smoke test first (a few hundred S1 entities, all countries):

```bash
python src/pipeline.py predict --test-dir data/dataset/test --model-dir models --out-dir output_smoke --limit-s1 300
```

Full run:

```bash
python src/pipeline.py predict --test-dir data/dataset/test --model-dir models --out-dir output
```

The run processes one country at a time, writes per-country part files (`_part_m_<country>.tsv`, `_part_c_<country>.tsv`) and merges them into the two final files.

Useful options: `--threshold` (override the stored threshold), `--top-k` (candidates kept per S1 and source), `--only-countries` (debug), and `--gt` (see below).

## 5. Validate the output

```bash
python data/utils/validate_submission.py \
    --matching output/matching_results.tsv \
    --candidate output/candidate_pairs.tsv \
    --test-dir data/dataset/test
```

Add `--check-ids` if your copy of the validator supports it, to confirm every id exists in the test data.

## 6. Check a threshold on a labelled slice

Because the test set is denser than a 5% sample, it is worth checking the threshold on a denser labelled slice of the training data. Build a slice of the training files with their ground truth, then run:

```bash
python src/pipeline.py predict --test-dir <slice_dir> --model-dir models --out-dir <out_dir> --gt <slice_ground_truth.tsv>
```

This prints macro F0.5 for every threshold, so you can pick the best one and pass it with `--threshold`.

## 7. Run the tests

```bash
python -m pytest tests -q
```

## 8. Common problems

| Problem | Cause and fix |
|---|---|
| Data files are about 130 bytes | They are Git LFS pointers. Download the real files. |
| `MemoryError` or the process is killed | Lower `s1_chunk` in `src/config.py`, close other programs, and run one country at a time with `--only-countries`. |
| Zip is far larger than expected | A Jupyter `.ipynb_checkpoints` folder inside `output/` was included. Delete it before zipping. |
| Numba or Streamlit warnings after `pip install` | They come from other packages in a shared Anaconda environment and do not affect this pipeline. Use a fresh environment. |
