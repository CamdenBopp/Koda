# ARC-Challenge dataset and provenance specification

## Scope and finding

ARC-Challenge provides a feasible, small, public multiple-choice science benchmark. This inspection read only `allenai/ai2_arc` data, card, and repository metadata; no upstream executable dataset script or other repository was inspected or executed. No model weights were fetched. The official validation split has **299 rows** and test has **1,172 rows**. Both complete splits together download as **259,551 bytes** of Parquet and convert to **533,999 bytes** of JSONL. These are declared evaluation splits, not newly invented prompts. Their public availability does not establish that any model has never trained on them, and this document makes no model quality claim.

Repository: [https://huggingface.co/datasets/allenai/ai2_arc](https://huggingface.co/datasets/allenai/ai2_arc). Pin **`210d026faf9955653af8916fad021475a3f00453`**. The metadata reports that revision's card commit as “Add paper to dataset card (#5)” dated 2023-12-21 15:09:48 UTC. Both data files were last changed by data commit `16644173ab25fa007c815e3204a8b59a4034ba1b` (“Convert dataset to Parquet (#4)”, 2023-12-21 14:27:58 UTC). Mutable branch names must not be used as integrity identifiers.

[Immutable card](https://huggingface.co/datasets/allenai/ai2_arc/blob/210d026faf9955653af8916fad021475a3f00453/README.md); card bytes SHA-256 `4a293e352253d771604725c978adcea71ee6504e89ed40e1cb0024ecafa9b37e`. Evidence is cached under `/Users/camden/Library/Caches/KodaResearch/arc-dataset` in `api-metadata.json`, `tree.json`, and `README.md`. The compact machine-readable companion is `/Users/camden/Koda/Research/Artifacts/arc-dataset-manifest.json`.

## Exact upstream assets

The pinned repository tree contains Parquet shards, a card and Git attributes; **no raw JSON or JSONL asset is present**. The table below describes downloaded bytes, not the card's logical uncompressed size estimates. The card's older prose mentions much larger downloads; those figures do not describe these pinned Parquet assets.

| Split | Rows | Bytes | SHA-256 |
| --- | ---: | ---: | --- |
| validation | 299 | 55,743 | `395a5c88d1580d69855fbaee9450270578df1ad5af6259771cd0a42c20e99f05` |
| test | 1,172 | 203,808 | `62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9` |

validation immutable download: [ARC-Challenge/validation-00000-of-00001.parquet](https://huggingface.co/datasets/allenai/ai2_arc/resolve/210d026faf9955653af8916fad021475a3f00453/ARC-Challenge/validation-00000-of-00001.parquet).

test immutable download: [ARC-Challenge/test-00000-of-00001.parquet](https://huggingface.co/datasets/allenai/ai2_arc/resolve/210d026faf9955653af8916fad021475a3f00453/ARC-Challenge/test-00000-of-00001.parquet).

Hashes were computed from complete downloaded file bytes and match the Hugging Face repository's LFS SHA-256 objects. The local filenames are `validation-00000-of-00001.parquet` and `test-00000-of-00001.parquet` in the cache. There is one validation row group and two test row groups. Train is a separately declared split with 1,119 rows; no train file was downloaded or inspected. ARC-Easy is outside this specification.

## Data contract

Each UTF-8 JSONL line is one object, with this language-neutral schema:

```text
id: nonempty string
question: nonempty string
choices:
  text: ordered array of nonempty strings
  label: ordered array of nonempty strings
answerKey: nonempty string
```

The actual Parquet type for `choices` is a struct containing two lists of strings. It is not an array of choice objects. Choice index `i` pairs `choices.label[i]` with `choices.text[i]`. The two arrays have equal length, labels are unique within a row, and `answerKey` equals exactly one supplied label. Compare strings exactly: an answer key is neither a zero-based index nor necessarily a letter. Keep row text, labels, choice order, whitespace, punctuation, and capitalization unchanged. Do not normalize numeric strings into numbers or map them to letters. Swift Foundation can decode these UTF-8 JSON records without a Parquet or Python runtime dependency.

All 1,471 rows passed checks for expected keys, nonempty string fields and choices, matching choice/text lengths, unique labels, and an answer key contained in the labels. Top-level Parquet null counts are zero. All arrays' individual values were also checked. These invariants are observations of this pinned version, not promises about future revisions.

| Choice count | Validation | Test |
| --- | ---: | ---: |
| 3 | 3 | 4 |
| 4 | 295 | 1,165 |
| 5 | 1 | 3 |

| Original label sequence | Validation rows | Test rows |
| --- | ---: | ---: |
| A, B, C, D | 291 | 1,144 |
| A, B, C | 3 | 3 |
| A, B, C, D, E | 1 | 3 |
| 1, 2, 3, 4 | 4 | 21 |
| 1, 2, 3 | 0 | 1 |

Answer-key frequencies are included in the manifest. A fixed A–D reader would reject or misrepresent valid data.

## Deterministic extraction and identity

The provided JSONL is a complete, mechanical, value-preserving conversion, with no selection, sorting of rows, shuffling, deduplication, text cleanup, or answer changes. Original row order means physical Parquet row-group order followed by physical row order within each group, as returned by PyArrow `read_table(...).to_pylist()` for the single shard. Rows use zero-based source indices. JSON object keys are sorted only for deterministic serialization; choice arrays retain their original order.

Conversion used already installed **CPython 3.11.18** and **PyArrow 14.0.2**, invoked as:

```sh
/opt/homebrew/bin/python3.11 /Users/camden/Library/Caches/KodaResearch/arc-dataset/convert_parquet_to_jsonl.py
```

The conversion algorithm is: read the single local Parquet file with `pyarrow.parquet.read_table`; convert to Python row values; serialize each row using `json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)`; append one LF; encode UTF-8. The converter is locally authored data handling code, not an upstream executable. Its SHA-256 is `4937c988374ca194ffa4c33c38278eb0c139b8acc34c719e7d12996b97f3a602`. The cache retains it and `conversion-summary.json`; no new package installation was required. A clean environment may use any non-code Parquet reader implementing the same mapping and serialization, verifying the resulting hashes.

| Split | Complete JSONL cache filename | Bytes | SHA-256 |
| --- | --- | ---: | --- |
| validation | `ARC-Challenge-validation.jsonl` | 109,232 | `3942ac33409d6a3867ee8bf063835211b7d2c05e4caa7ee6022001d14c21655f` |
| test | `ARC-Challenge-test.jsonl` | 424,767 | `a00c3127fa2437025957049bb97760ce0e7e974bcf5a918b7621f36ab9c3fed8` |

The files live in the external research cache, outside Koda source. Their identity includes every original row ID in order. Ordered-ID fingerprints hash UTF-8 `id + LF` concatenated for all rows:

| Split | First ID | Last ID | Ordered-ID SHA-256 |
| --- | --- | --- | --- |
| validation | `Mercury_SC_407695` | `Mercury_7082145` | `cfcc765f49144eb2546838427b5c584a10d097b3eede606ddd87d7a4e55a23e5` |
| test | `Mercury_7175875` | `MEA_2013_8_15` | `9153df8978906ea972d817cb0c1998fd3184ef121ab786629fcc52acda99a9e7` |

Matching `ARC-Challenge-{split}.ids.txt` files are cached. Exact data hashes plus row indices establish all row identities without expanding the manifest into a list of every record.

## Split use and duplicates

Use validation for prompt/output parsing choices, then freeze those choices before reporting test results. Preserve official split names in results and never silently combine validation and test into one named test set. A bounded vendored subset can take the first N original rows of each split independently, but must record the split, N, each zero-based original index and ID, the complete-source JSONL hash, the upstream Parquet hash and pinned revision, as well as the subset's own byte hash. Publish its selection rule before running evaluation. Report exactly how many examples were scored; a prefix or other fixed subset is not a full ARC score. Do not replace a dataset record with newly authored data if it is inconvenient to parse. Complete split data is already comfortably small if a subset is unnecessary.

There are **zero duplicate IDs within either split and zero IDs shared between validation and test**. There are no repeated question strings within validation. Exact string equality finds two repeated-question pairs within test:

- indices 426 (`TIMSS_2003_8_pg47`) and 582 (`Mercury_SC_LBS10597`);
- indices 783 (`Mercury_7116183`) and 1101 (`Mercury_406639`).

Two exact question strings also cross official validation/test boundaries under different IDs:

- validation index 23 (`MCAS_2000_8_10`) and test index 719 (`Mercury_7075023`);
- validation index 171 (`Mercury_7175455`) and test index 634 (`Mercury_410026`).

These are question-string matches, not a claim that complete rows/choices are identical. No deduplication was applied. The repeated text limits independence between the published splits; any deduplicated experiment must be named as a derived variant and record exclusions. Train overlap and model-training contamination were not assessed.

## License, attribution, and provenance caveats

The pinned card's YAML declares **`cc-by-sa-4.0`**. However, its Licensing Information prose is still an incomplete placeholder and the inspected tree has no standalone LICENSE or underlying per-question rights notices. This inspection therefore establishes the **repository's declared license**, not an independent verification of ownership or permissions for every source question. The source/annotation/limitations sections are also incomplete. Do not claim additional clearance.

When copying or distributing these data, retain the declared **CC BY-SA 4.0** attribution and license link, identify the dataset source and revision, and describe conversion/selection changes. Adapted dataset material must preserve the applicable ShareAlike license conditions; avoid adding restrictions incompatible with that license. These are a conservative handling summary of the declared license, not independently checked legal advice. The license text itself was not fetched because inspection was restricted to this dataset repository. The official license reference is https://creativecommons.org/licenses/by-sa/4.0/ . A mechanical format conversion's status as an adaptation need not be resolved by relabeling anything: distribute the derived data under the same declared terms. Koda's own source-code license does not replace the dataset's terms; keep data attribution/license notices separate from MIT code notices.

Suggested notice to ship with copied data:

> ARC (AI2 Reasoning Challenge), Clark et al. (2018), supplied through Allen Institute for AI's `allenai/ai2_arc` dataset on Hugging Face, revision `210d026faf9955653af8916fad021475a3f00453`. The dataset card declares CC BY-SA 4.0: https://creativecommons.org/licenses/by-sa/4.0/ . Data source: https://huggingface.co/datasets/allenai/ai2_arc . This copy was mechanically converted from Parquet into JSONL, preserving question text, choices, labels, answers and original row order. Any subset selection is documented in its manifest. The card's detailed licensing section is incomplete; underlying question ownership has not been independently verified.

The card credits the 2018 ARC paper by Peter Clark, Isaac Cowhey, Oren Etzioni, Tushar Khot, Ashish Sabharwal, Carissa Schoenick and Oyvind Tafjord, titled *Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge*, arXiv:1803.05457v1. Its paper link is provenance supplied by the card; neither the paper nor other repositories were inspected. Include that citation alongside source/license attribution when reporting benchmark results.
