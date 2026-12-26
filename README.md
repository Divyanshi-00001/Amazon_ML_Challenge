<div align="center">

![Business Entity Resolution](docs/assets/banner.png)

# Business Entity Resolution at Scale
### Amazon ML Challenge 2026 · Team PrecisionPack

**Turning 131.6 million candidate pairs into one owner per record, on a CPU, with a model you can explain in five minutes.**

![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-4.7-9ACD32)
![Validation](https://img.shields.io/badge/validation%20F0.5-0.9800%20%7C%200.9688-blue)
![CPU only](https://img.shields.io/badge/hardware-CPU%20only-lightgrey)
![License](https://img.shields.io/badge/license-MIT-green)

</div>

---

## At a glance

![Overview of the solution](docs/assets/overview.png)

| Validation macro F0.5 (5% sample) | Validation macro F0.5 (3x denser) | Blocking recall | Candidates per S1 |
|:---:|:---:|:---:|:---:|
| **0.9800** | **0.9688** | **97.6%** | **about 50 to 80** |
| 21,868 held-out entities | 331,023 entities never used in training | labelled 5% sample | after top-K and tie extension |

| Test S1 entities resolved | Candidate pairs scored | Matches submitted | Run time |
|:---:|:---:|:---:|:---:|
| **1,732,544** | **about 131.6 million** | **6,115,560** (3.53 per S1) | **5 h 27 min, CPU only** |

> **Read this first.** Every score here is a *validation* score on labelled training data that the model did not see. The test set has no public answer key, so the real test score is not known from this repository. France appears only in the test set, so no France score is claimed. See [Limitations](#limitations).

---

## Objectives

| # | Objective | Why it matters | Outcome |
|:-:|---|---|---|
| 1 | **Maximise macro F0.5** | The metric weights precision over recall. One wrong match on a business that has no match scores that business 0. | **0.9800** and **0.9688** validation |
| 2 | **Keep recall high at the blocking stage** | A true match that is never retrieved can never be predicted. | **97.6%** blocking recall (93.9% in the first version) |
| 3 | **Run on modest hardware** | There is no GPU or large server. | CPU only. One country at a time, S1 in chunks of 5,000. **131.6M pairs in 5 h 27 min** |
| 4 | **Avoid validation leakage** | A model that has seen a business's matches will look better than it is. | Splits grouped by S1 entity. 331,023 entities never used in training |
| 5 | **Check the model under test-like density** | The test universe is denser than a small training sample. | A denser labelled slice caught a model that looked good on sparse data (see below) |
| 6 | **Generalise to an unseen country** | France has no training labels. | Country is never a feature. **Not verified**: no France labels exist |
| 7 | **Follow the rules** | No external APIs, lookups or data, and models of at most 8B parameters. | Only the provided data. No pretrained models. LightGBM (MIT) |

---

## The problem

Three tables describe the same real-world businesses: **S1** (the reference list), **S2** and **S3** (noisy copies). For every S1 business, find all S2/S3 records that refer to it. There are no shared ids, an S1 business can have zero, one or many matches, and matches never cross countries.

The score is the **macro-averaged per-entity F0.5**. F0.5 counts precision twice as much as recall, and every S1 business counts equally. A business with no true match scores 1.0 only if we predict nothing for it.

| Noise in the data | Example |
|---|---|
| Typos and word order | `Lakshmi` vs `Laxmi`, `Pharmacy Sri Lakshmi` |
| Legal-form noise | `Pvt Ltd`, `LLC`, `SARL` |
| Domain-style names | `thconcord.com` |
| Other scripts | Tamil and Devanagari names and states |
| Address damage | missing or `null`, reordered parts, `45ND`, `0684`, `Street` as `Saint` |

**The core difficulty is size.** With 1.7 million S1 businesses and about 10 million S2/S3 records, comparing every pair means roughly 10^13 comparisons. The solution first builds a short candidate list for each business, then judges only those.

---

## Pipeline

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

| Step | What it does | Key number |
|:-:|---|---|
| **1. Normalise** | Offline romanisation (`unidecode`), legal-suffix removal, address abbreviation and state maps, ordinal and leading-zero cleanup, and a vowel-free "skeleton" of each name. | US, India, France |
| **2. Block** | Several hashed keys per record (name prefix, skeleton, name tokens, number plus address, address tokens, number plus name). Two records are candidates if they share a key. Very common keys are dropped and rare keys weigh more. Each S1 keeps its top 25 per source plus ties. | **97.6%** recall, about **131.6M** pairs on test |
| **3. Features** | 55 numbers per pair: 19 name, 18 address, 10 IDF-weighted coverage (typo tolerant), 8 blocking. Country is never a feature. | **55** features |
| **4. Model** | LightGBM binary classifier trained on a 5% sample with an 80/20 split grouped by S1 entity. | 63 leaves, 400 rounds |
| **5. Decide** | Each S2/S3 record goes only to the S1 that scores highest for it, then pairs below the threshold are dropped. An S1 with nothing left gets an empty list. | threshold **0.8** |

---

## Results

### Headline validation scores

| Check | Entities | Macro F0.5 |
|---|---:|---:|
| Validation split, same density as the training sample (threshold 0.75) | 21,868 | **0.9800** |
| Denser slice, 3x more competing records (threshold 0.80) | 331,023 | **0.9688** |
| ↳ United States | | 0.9727 |
| ↳ India | | 0.9628 |

On the denser slice: micro precision **0.9872**, micro recall **0.9443**, blocking recall **0.9718**, singleton score **0.922**. Re-scoring the written TSV files independently gave 0.9687.

### What each change added

| Change | Measured on | Before | After |
|---|---|---:|---:|
| More blocking keys (number-free address key, number plus name keys) | blocking recall | 93.9% | **97.6%** |
| IDF-weighted, typo-tolerant coverage features | validation macro F0.5 | 0.9776 | **0.9800** |
| Same features | France sample (unlabelled), matches per S1 | 4.80 | **4.18** |
| Tie extension on the top-K cut | candidates per S1 | 46 | **65** |
| Second-stage "competition" model (**removed**) | validation at the same density | stage 1 only | **+0.004** |
| Same second-stage model (**removed**) | US score on the 3x denser slice | 0.97 | **below 0.70** |

The last row is the most useful lesson: a model that looked better on sparse data failed when the data was denser, so it was removed. Details are in [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md).

### Threshold sensitivity (5% validation split)

| Threshold | 0.30 | 0.50 | 0.70 | **0.75** | 0.80 | 0.90 | 0.95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Macro F0.5 | 0.9755 | 0.9788 | 0.9798 | **0.9800** | 0.9799 | 0.9773 | 0.9718 |

The score is within 0.003 of the best between 0.5 and 0.9, so the result does not depend on a lucky threshold.

### Full test-set run

| Country | Candidate pairs |
|---|---:|
| France | 20,297,484 |
| India | 61,163,067 |
| United States | 50,132,544 |
| **Total** | **131,593,095** |

The official `validate_submission.py` passed on the final files. 4.0% of S1 rows have an empty match list (the training singleton rate is 5.6%).

---

## Key technical ideas

> **1. One owner per record.**
> The training data shows each S2/S3 record belongs to at most one S1. Giving each record only to its highest-scoring S1 removes many false matches at no extra modelling cost, and it does not depend on how dense the data is.

> **2. Redundant, scale-aware blocking.**
> Several different keys per record mean one typo or one noisy number cannot hide a match. Key caps scale with the size of the country, so the behaviour stays the same on a small sample and on the full test set.

> **3. Rare words count more.**
> Sharing "Lakshmi" is strong evidence, and sharing "road" is almost none. IDF-weighted coverage features encode that, and they cut over-merging on France-like template names.

> **4. A density check that caught a bad model.**
> Validating only at the density of the training sample would have kept a second-stage model that collapsed on denser data. Always test on data that looks like the real test conditions.

> **5. Country is never a feature.**
> It is only a hard partition. An unseen country therefore goes through the same rules as the countries the model learned from.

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

A trained model is already included in `models/`, so you can skip training. The step-by-step guide is in [`docs/REPRODUCTION.md`](docs/REPRODUCTION.md).

### System requirements

| Resource | Requirement |
|---|---|
| Python | 3.10 or newer |
| GPU | none |
| CPU | 2 cores or more |
| RAM | training peaks at about 5 GB. Prediction is built to stay bounded (one country at a time, chunks of 5,000 S1) |
| Run time | training about 10 minutes. Full test prediction 5 h 27 min on the team's laptop |
| Disk | the two output files and the code zipped to about 762 MB |
| Network | none. No pretrained weights are downloaded |

---

## Output

| File | Content |
|---|---|
| `output/matching_results.tsv` | `source1_entity_id` and its comma-separated matched S2/S3 ids (empty if none). 6,115,560 matches on the test set |
| `output/candidate_pairs.tsv` | the candidate ids that survived blocking and scoring for each S1 |

Both files are large and git-ignored. Regenerate them with the commands above.

---

## Models and rules

| Model | Role | Size | Licence |
|---|---|---|---|
| LightGBM 4.7 | pair classifier | tree ensemble (`models/model.txt`, 2.8 MB) | MIT |

No pretrained models, no API models, no external data and no LLM-generated data. Only the provided training files were used. `unidecode` is used offline as a library for romanisation.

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
├── scripts/
│   └── make_figures.py # regenerates the banner and overview from models/metrics.json
├── docs/
│   ├── METHODOLOGY.md  # full write-up, including failed experiments
│   ├── REPRODUCTION.md # step-by-step commands
│   └── assets/         # banner.png, overview.png
├── data/               # put the challenge data here (git-ignored)
└── output/             # result files (git-ignored)
```

---

## Limitations

- **No test score here.** All numbers are validation scores on labelled training data. The true test score is unknown.
- **France is unverified.** It has no labels. On an unlabelled sample it produced 4.3 matches per S1 against 3.46 in training truth, which suggests some over-merging. Language-specific fixes for French names and addresses were not built.
- **Where the remaining loss is.** On the denser slice, about 2.8% of true matches are never retrieved by blocking and about 2.7% are retrieved but scored below the threshold. The most common false positives are near-identical look-alikes that differ only in the house number.
- **Density matters.** The real test universe is denser than any slice used for validation, so the threshold may not be optimal there.
- **No neural reranker.** The model uses hand-built string features only.

## Ideas for next time

- House-number edit features (one digit off, swapped digits, containment).
- Unsupervised French rules learned from the test inputs' own word statistics (check the competition rules first).
- A competition-aware second stage trained to be robust to density, with cross-fitted scores.
- A small reranker for the uncertain middle band of probabilities.

Some of these ideas come from reading a public write-up of another team's solution (<https://github.com/AdityaOnam/Amazon-ML-Challenge>). No code was copied from it.

---

## Team

| Member | Role | Institute | GitHub |
|---|---|---|---|
| Divyanshi Agarwal | Team member | Graphic Era | [@Divyanshi-00001](https://github.com/Divyanshi-00001) |
| *add name* | *add role* | *add institute* | *add link* |

<div align="center">

**Team PrecisionPack** · Amazon ML Challenge 2026 · MIT licence

</div>
#   A m a z o n _ M L _ C h a l l e n g e  
 