# Output folder

`python src/pipeline.py predict ...` writes two files here:

| File | Content |
|---|---|
| `matching_results.tsv` | one row per Source 1 entity: `source1_entity_id` and its comma-separated matched S2/S3 ids (empty if none) |
| `candidate_pairs.tsv` | one row per Source 1 entity: the candidate ids that survived blocking and scoring |

Both files are large (hundreds of MB for the full test set) and are git-ignored.
Regenerate them with the commands in `docs/REPRODUCTION.md`.
