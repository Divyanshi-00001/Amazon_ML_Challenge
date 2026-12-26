# Methodology

Team PrecisionPack · Amazon ML Challenge 2026 · Business Entity Resolution

This document explains what the pipeline does, why each choice was made, how it was validated, and what did not work. Every number is from `models/metrics.json` or from the full test run, and each is labelled as validation or test.

---

## 1. The task in one paragraph

For every Source 1 (S1) business, find all Source 2 / Source 3 records that describe the same real business. There are no shared ids. A business can have zero, one or many matches. The score is the macro-average over S1 businesses of an F0.5 score, where a business with no true match scores 1.0 only if nothing is predicted for it.

## 2. What the data audit found, and what each finding changed

| Finding (training data) | Design decision it led to |
|---|---|
| S1 / S2 / S3 have 2.21M / 5.03M / 5.29M records; the test set has 1.73M / 4.89M / 5.08M | Comparing every pair (about 10^13) is impossible, so use blocking |
| Each S2/S3 record matches **at most one** S1 entity | One-owner assignment rule: a record goes only to its best-scoring S1 |
| Matches **never cross countries** | Country is a hard partition for blocking and for memory (one country at a time), never a model feature |
| 5.6% of S1 entities are singletons, and any wrong match on one scores 0 | Precision-first threshold |
| About 26% of S2/S3 records match nobody and look like real businesses | They act as hard negatives in training and are the main source of false positives |
| Noise: typos, domain-style names, other scripts, missing or `null` addresses, reordered parts, `45ND`, `0684` | Heavy normalisation and typo-tolerant features |
| France appears only in the test set | No country-specific features, so the model has nothing to unlearn for France |

## 3. Pipeline

### 3.1 Normalisation (`src/normalize.py`)

All rules are static and offline.

- **ASCII romanisation** with `unidecode`, so names and addresses in Tamil or Devanagari become Latin letters.
- **Legal suffixes removed** (inc, llc, pvt, ltd, sarl, sas and similar).
- **Domain-style names** such as `thconcord.com` lose their top-level domain.
- **Address cleanup:** abbreviation map (Rd to road), US and Indian state names to short codes, ordinals stripped (`45ND` becomes `45`), leading zeros stripped (`0684` becomes `684`), `null` treated as empty.
- **Skeleton:** a vowel-free, sound-merged version of the name (for example `laxmi` and `lakshmi` both become `lksm`), used to compare romanised native-script text with Latin text.
- **Token weights:** each token gets an IDF weight computed per country, used later by the coverage features.

### 3.2 Blocking (`src/blocking.py`)

A record gets several hashed keys, each prefixed with its country:

| Key | Built from |
|---|---|
| `AN` | house number plus a prefix of the address tokens |
| `AA` | two address-token prefixes (no number) |
| `A1` | a single address token |
| `NS` | the first characters of the squashed name |
| `NK` | the first characters of the name skeleton |
| `NT` | name-token prefixes |
| `NN`, `NQ` | house number combined with the name or skeleton |

Two records become a candidate pair if they share at least one key.

- **Stop-key cap:** a key shared by more than `max(400, 0.0012 x N)` records is dropped (N is the number of S2/S3 records in the country). The cap scales with N so the behaviour does not change with the size of the data.
- **Scale-invariant weight:** each shared key gets weight `log(N / block size)`, so rare keys count more.
- **Selection:** each S1 keeps its top 25 per source, plus ranks 25 to 49 whose weight is at least 0.9 of the 25th. The tie extension helps when many records tie at the cut-off (common in dense countries).
- **Chunking:** S1 is processed in chunks of 5,000 entities, one country at a time, to bound memory.

Blocking recall went from 93.9% in the first version to about 97.6% after adding the number-free address key (`AA`) and the number-plus-name keys (`NN`, `NQ`). The misses were true matches that shared no key because of noisy numbers or a key being capped.

### 3.3 Features (`src/features.py`)

55 features per pair, in four groups.

| Group | Count | Examples |
|---|---:|---|
| Name | 19 | fuzzy ratios, token-sort and token-set, Jaro-Winkler, edit distance on the squashed name, skeleton similarity, token Jaccard, prefix and containment flags, lengths |
| Address | 18 | empty-address flags, fuzzy scores, number overlap and conflicts, first-number equality, long-token overlap, length difference |
| IDF-weighted coverage | 10 | share of the weighted tokens covered on each side (typo tolerant), the biggest unmatched weight, matched weight |
| Blocking | 8 | number of shared keys (all, address, name), key weights, smallest block size, rank, source (S2 or S3) |

The coverage features were added because of France. Many French names are built from the same template words, and without a weight, a shared common word looked like evidence. Weighting by rarity reduced over-merging (matches per entity on an unlabelled France sample fell from 4.80 to 4.18) and raised the validation score from 0.9776 to 0.9800.

### 3.4 Model (`src/model.py`)

LightGBM binary classifier: 63 leaves, learning rate 0.08, 400 rounds, 80% feature and row sampling. Training uses a 5% sample of S1 entities plus their matches and a proportional share of orphan records. The 80/20 split is **grouped by S1 entity**, so no business appears in both training and validation.

### 3.5 Decision rule

1. **One owner per record.** Sort scored pairs by probability and keep only the best S1 for each S2/S3 record.
2. **Threshold.** Keep pairs with probability at least 0.8. An S1 with nothing left gets an empty list.

The threshold was 0.75 on the 5% validation split and 0.80 on a 3x denser labelled slice. The curve is flat between 0.7 and 0.9, and the denser slice is closer to the test conditions, so 0.8 was used.

## 4. Validation protocol

1. **5% validation split.** Entity-grouped 80/20 split inside the training sample: macro F0.5 = 0.9800 at 0.75 (21,868 entities), singleton score 0.9612.
2. **Denser slice.** A labelled 15% slice of the training data (331,023 S1 entities, none used for training), which has about 3 times more competing records per business. Macro F0.5 = 0.9688 at 0.80 (US 0.9727, India 0.9628), micro precision 0.9872, micro recall 0.9443, singleton score 0.922, blocking recall 0.9718. Re-scoring the written TSV files independently gave 0.9687.
3. **Format check.** The official validator passed on the output of the denser slice and on the final test files.

Why the second check matters: the test set is denser than a 5% sample, and anything that depends on density can look good in the first check and fail in the second (see section 6).

## 5. Full test run

| Item | Value |
|---|---:|
| S1 entities | 1,732,544 |
| Candidate pairs: France / India / US | 20,297,484 / 61,163,067 / 50,132,544 |
| Total candidate pairs | about 131.6 million |
| Predicted matches | 6,115,560 (3.53 per S1) |
| S1 rows with an empty match list | 68,844 (4.0%) |
| Run time | 5 h 27 min (about 6,700 pairs per second), CPU only |
| Official validator | passed |

The training singleton rate is 5.6%, so 4.0% empty rows means the model matched slightly more entities than training would suggest. This may reflect real differences in the test data or over-matching, and without test labels it cannot be told apart.

## 6. What did not work

**A second-stage "competition" model.** It added features such as how many S1 entities claim the same record and the probability rank inside an S1's list. At the same data density it improved validation by +0.004 (0.9799). On the 3x denser slice, the US score fell from 0.97 to below 0.7, because the features depend on how crowded the universe is, and the model had learned the density of the training sample. It was removed. The one-owner rule keeps the useful part of the competition signal and does not depend on density.

**Other lessons**

- Featurising all pairs at once, string ids in joins, and a fork-based process pool all caused out-of-memory crashes. The fixes were batched float32 matrices, integer row-index codes, a spawn-based pool and per-country part files.
- Stale cached frames with an old key format gave misleading recall numbers until regenerated.
- Validation at the same density as training is not enough when the test set is denser.

## 7. Error analysis (denser slice)

- About **2.8%** of true matches are never retrieved by blocking. No later step can recover them.
- About **2.7%** of true matches are retrieved but scored below the threshold (noisy house numbers, changed names).
- Common false positives are near-identical look-alike records, often neighbouring branches that differ only in the house number.
- Singletons score lower than other entities (0.922) because one wrong candidate costs the whole entity.

## 8. Limitations

- No test score is claimed. There is no answer key for the test set.
- France has no labels, so nothing about its accuracy is verified. An unlabelled sample showed 4.3 matches per S1 against 3.46 in training truth, which points to some over-merging.
- The model is a gradient-boosted tree on hand-built features. It has no learned text representation, so semantic changes in names (an unrelated trade name at the same address) are missed.

## 9. Ideas for improvement

1. House-number edit-type features.
2. Unsupervised French normalisation built from the test inputs' own word statistics (confirm it is allowed first).
3. A competition-aware second stage trained to be robust to density (for example by dropping a random share of S1 during training) with cross-fitted scores.
4. A small cross-encoder only for pairs in an uncertain probability band.
5. Report macro F0.5 by country and by singleton or non-singleton on every experiment.

## 10. Rules compliance

- No external APIs, lookups or data. The only inputs are the provided files.
- No pretrained models. LightGBM (MIT) is trained from scratch.
- All hand-written tables (legal suffixes, address abbreviations, US and Indian state names) are in `src/normalize.py`.
- `unidecode` is used offline as a software library for romanisation.
