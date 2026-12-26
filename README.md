# Business Entity Resolution at Scale

### Amazon ML Challenge 2026 · Team PrecisionPack

**A CPU-only pipeline that matches 1.7 million businesses across three noisy sources: blocking, a LightGBM pair model, and a one-owner decision rule.**

![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-4.7-9ACD32)
![Validation](https://img.shields.io/badge/validation%20F0.5-0.9688%20(dense%20slice)-blue)
![License](https://img.shields.io/badge/license-MIT-green)

---

## At a glance

| Validation macro F0.5 (5% sample) | Validation macro F0.5 (3x denser, unseen entities) | Blocking recall | Candidates per S1 |
|:---:|:---:|:---:|:---:|
| **0.9800** | **0.9688** | **97.6%** | **about 50 to 80** |
| 21,868 held-out entities | 331,023 entities never used in training | measured on the labelled 5% sample | after top-K and tie extension |

| Test S1 entities resolved | Candidate pairs scored | Matches submitted | Run time (CPU only) |
|:---:|:---:|:---:|:---:|
| **1,732,544** | **about 131.6 million** | **6,115,560** (3.53 per S1) | **5 h 27 min** |

> **What these numbers mean.** Every score above comes from labelled *training* data that the model did not see. The test set has no public answer key, so the real test score is not known from this repository. France appears only in the test set, so no France score is claimed anywhere here. See [Limitations](#limitations).

---

## The problem

Three tables describe the same real-world businesses: **S1** (the reference list), **S2** and **S3** (noisy copies). For every S1 business, find all S2/S3 records that refer to it. There are no shared ids, an S1 business can have zero, one or many matches, and matches never cross countries.

The score is the **macro-averaged per-entity F0.5**. F0.5 counts precision twice as much as recall, and every S1 business counts equally. A business with no true match scores 1.0 only if we predict nothing for it, and any wrong match on it scores 0.

| Noise in the data | Example |
|---|---|
| Typos and word order | `Lakshmi` vs `Laxmi`, `Pharmacy Sri Lakshmi` |
| Legal-form noise | `Pvt Ltd`, `LLC`, `SARL` |
| Domain-style names | `thconcord.com` |
| Other scripts | Tamil and Devanagari names and states |
| Address damage | missing or `null`, reordered parts, `45ND`, `0684`, `Street` as `Saint` |

---

## Approach

```mermaid
flowchart TD
    A["Three sources<br/>S1, S2, S3 (per country)"] --> B["1. Normalise<br/>romanise, drop legal suffixes,<br/>clean addresses, build keys"]
    B --> C["2. Block<br/>hashed keys, IDF weights,<br/>top-25 per source + ties"]
    C --> D["3. Features<br/>55 name, address,<br/>IDF-coverage, blocking signals"]
    D --> E["4. LightGBM<br/>match probability per pair"]
    E --> F["5. Decide<br/>best S1 per record,<br/>threshold 0.8"]
    F --> G["matching_results.tsv<br/>candidate_pairs.tsv"]
    T["Training sample (5%)<br/>grouped 80/20 split"] -.-> E
    V["Denser labelled slice<br/>threshold check"] -.-> F
```

| Step | What it does | Why |
|:-:|---|---|
| **1. Normalise** | Offline romanisation (`unidecode`), legal-suffix removal, address abbreviation and state maps, ordinal and leading-zero cleanup, and a vowel-free "skeleton" of each name. | Records in different scripts or spellings must look alike before they can be compared. |
| **2. Block** | Every record gets several hashed keys (name prefix, skeleton, name tokens, number plus address, address tokens, number plus name). Two records are candidates if they share a key. Very common keys are dropped, rarer keys weigh more (IDF), and each S1 keeps its top 25 per source plus ties. | Comparing everything is about 10^13 pairs. Several redundant keys mean one typo does not break the match. |
| **3. Features** | 55 numbers per pair: 19 name, 18 address, 10 IDF-weighted coverage (typo tolerant), 8 blocking. Country is never a feature. | The classifier only sees similarity evidence, so an unseen country (France) is handled the same way. |
| **4. Model** | LightGBM binary classifier, trained on a 5% sample with an 80/20 split grouped by S1 entity. | Fast, runs on a laptop, easy to explain, strong on tabular similarity features. |
| **5. Decide** | Each S2/S3 record goes only to the S1 that scores highest for it, then pairs below the threshold (0.8) are dropped. An S1 with no pair left gets an empty list. | The training data shows each record has at most one owner. The threshold protects precision. |

More detail, including what failed, is in [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md).

---

## Results

### Validation (all on labelled training data the model did not see)

| Check | Entities | Macro F0.5 |
|---|---:|---:|
| Validation split, same density as training sample (threshold 0.75) | 21,868 | **0.9800** |
| Denser slice, 3x more competing records (threshold 0.80) | 331,023 | **0.9688** |
| ↳ United States | | 0.9727 |
| ↳ India | | 0.9628 |

Other numbers from the denser slice: micro precision 0.9872, micro recall 0.9443, blocking recall 0.9718, singleton score 0.922.

### Threshold sensitivity (5% validation split)

| Threshold | 0.30 | 0.50 | 0.70 | **0.75** | 0.80 | 0.90 | 0.95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Macro F0.5 | 0.9755 | 0.9788 | 0.9798 | **0.9800** | 0.9799 | 0.9773 | 0.9718 |

The curve is flat between 0.7 and 0.9, so the result does not depend on a lucky threshold.

### Full test-set run

| Country | Candidate pairs |
|---|---:|
| France | 20,297,484 |
| India | 61,163,067 |
| United States | 50,132,544 |
| **Total** | **about 131.6 million** |

The official `validate_submission.py` passed on the final files. 4.0% of S1 rows have an empty match list (the training singleton rate is 5.6%).

---

## Repository layout

```
.
├── README.md
├── LICENSE
├── requirements.txt
├── src/
│   ├── config.py       # hyper-parameters (block caps, top-K, LightGBM settings)
│   ├── normalize.py    # cleaning, romanisation, blocking keys, IDF token weights
│   ├── blocking.py     # candidate generation (hashed keys, top-K, tie extension)
│   ├── features.py     # the 55 pair features
│   ├── model.py        # LightGBM training, one-owner assignment, threshold
│   ├── evaluate.py     # the exact challenge metric (macro F0.5, singletons included)
│   ├── data_io.py      # TSV reading and writing
│   ├── parallel.py     # spawn-based process pool (bounded memory)
│   └── pipeline.py     # command line: `train` and `predict`
├── models/             # trained model, chosen threshold, validation metrics
├── tests/              # sanity tests for normalisation and the metric
├── docs/
│   ├── METHODOLOGY.md  # full write-up, including failed experiments
│   └── REPRODUCTION.md # step-by-step commands
├── data/               # put the challenge data here (git-ignored)
└── output/             # result files (git-ignored)
```

---

## Quick start

```bash
git clone <your-repo-url>
cd Business-Entity-Resolution
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# place the challenge data under data/dataset/{train,test}/  (see docs/REPRODUCTION.md)

# optional: retrain (about 10 minutes on 2 CPU cores)
python src/pipeline.py train --train-dir data/dataset/train --model-dir models --frac 0.05

# score the test set and write both submission files (a few hours on CPU)
python src/pipeline.py predict --test-dir data/dataset/test --model-dir models --out-dir output

python -m pytest tests -q
```

A trained model is already included in `models/`, so you can skip training.

---

## Limitations

- **No test score here.** All numbers are validation scores on labelled training data. The true test score is unknown.
- **France is unverified.** It has no labels. On an unlabelled sample, it produced 4.3 matches per S1 against 3.46 in training truth, which suggests some over-merging. Language-specific fixes for French names and addresses were not built.
- **Where the remaining loss is.** On the denser slice, about 2.8% of true matches are never retrieved by blocking, and about 2.7% are retrieved but scored below the threshold. The most common false positives are near-identical look-alikes that differ only in the house number.
- **Density matters.** The real test universe is denser than any slice used for validation, so the threshold may not be optimal there.
- **No neural reranker.** The model uses hand-built string features only.

## Ideas for next time

- House-number edit features (one digit off, swapped digits, containment).
- Unsupervised French rules learned from the test inputs' own word statistics (check the competition rules first).
- A competition-aware second stage that is trained to be robust to density, with cross-fitted scores.
- A small reranker for the uncertain middle band of probabilities.

Some of these ideas come from reading a public write-up of another team's solution (<https://github.com/AdityaOnam/Amazon-ML-Challenge>). No code was copied from it.

---

## Rules followed

CPU only. No external APIs or lookups, no pretrained models, no extra data: only the provided training files. LightGBM is MIT-licensed and tiny compared with the 8B-parameter limit.

## Team

| Member | Role | Institute | GitHub |
|---|---|---|---|
| Divyanshi Agarwal | Team member | Graphic Era | [@Divyanshi-00001](https://github.com/Divyanshi-00001) |
| *add name* | *add role* | *add institute* | *add link* |

## Licence

MIT. See [LICENSE](LICENSE).
#   A m a z o n _ M L _ C h a l l e n g e  
 