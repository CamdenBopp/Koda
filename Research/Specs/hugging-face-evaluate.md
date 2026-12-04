# Hugging Face Evaluate: independent behavioral specification

## Provenance and permitted boundary

Reviewed only the canonical [huggingface/evaluate repository](https://github.com/huggingface/evaluate), checked out outside Koda at `/tmp/koda-research/evaluate`, pinned to `a5db2ad54aaeadf15c7aa1f056bc6f7bbeeb7e5f` (inspection: 2026-11-07). No other projects informed this specification. This is original prose describing observable contracts and proposed Koda behavior, without copied implementation, translated code, or reproduction of internal organization.

The pinned root [LICENSE](https://github.com/huggingface/evaluate/blob/a5db2ad54aaeadf15c7aa1f056bc6f7bbeeb7e5f/LICENSE) is Apache-2.0. A filename scan found no separate NOTICE or additional license file in the checkout. Sample module headers, including accuracy, carry Apache-2.0 notices crediting the HuggingFace Datasets authors and contributors. If upstream material is later redistributed, preserve applicable copyright/attribution and license material, identify modifications, and carry any applicable notices; this spec does not authorize importing that material. Module metadata, dependencies, external models, and datasets require separate license checks.

## Behavioral contracts

An evaluation module has an identity, category, optional configuration/revision, declared input schema, descriptive metadata, and a named result mapping. Categories distinguish performance metrics against references, comparisons between model outputs, and measurements of data properties. Treat category as part of identity because names may overlap. Metadata can include explanation, citation, license, homepage, and references; absent metadata is not permission.

Input schemas describe individual observations; batches contain sequences of those observations. An interface should validate required fields, compatible types, equal paired lengths, and configuration before scoring. Evaluate exposes one-observation accumulation, batch accumulation, and direct computation. For supported deterministic modules, accumulating identical ordered observations in different batch sizes should produce the same final result. Results may contain multiple named values, vectors, or structured values: do not force every module into one scalar.

A combined evaluation runs several independent modules on their applicable inputs and merges their named outputs. Preserve distinct identities when result names collide; explicit aliases or forced prefixes make the output unambiguous. Combining scores is not automatically averaging them. Model comparisons can report agreement without establishing correctness; paired significance procedures additionally depend on aligned observations and their statistical assumptions.

Distributed correctness requires computing over the complete evidence or mathematically sufficient summaries. Unequal partition scores must not be averaged blindly, and nonlinear scores such as F1 cannot generally be reconstructed from partition F1 values alone. Evaluate documents shared temporary evidence storage and final computation by a designated process. Koda may use its own storage and concurrency design while preserving the global result contract.

## Reproducibility and execution boundaries

Record module identity and immutable revision, configuration and all score parameters, input/model/dataset fingerprints and splits, ordering and preprocessing, dependency/runtime versions, seed, execution environment, and output schema alongside results. Evaluate's saved-result metadata helps identify the environment but does not by itself capture all these facts. Its documented seed behavior concerns NumPy computation; that is not a guarantee of deterministic third-party models or hardware.

Loading a local or remote Evaluate module executes Python and may import additional packages, download resources, invoke model inference, or perform module-specific actions. A module identifier is executable software, not declarative metric data. The core package license does not establish rights for module dependencies, downloaded weights, evaluation inputs, or generated artifacts. Review each selected module/card, dependency set, resource provenance, and required data permissions independently. Keep optional execution in a separately managed Python environment, pin artifacts and dependencies, and expose required network/filesystem access explicitly. Do not automatically install or run arbitrary remote modules during native evaluation.

## Native Swift scope

A practical original subset comprises integer-label accuracy, binary precision/recall/F1 from confusion counts, exact label agreement between two model outputs, and basic counts/distributions of already supplied labels. Define positive label, averaging, weighting, zero-division, empty-input, and normalization policies explicitly. Implement the mathematics independently in Swift, with typed inputs and stable result names. Distinguish exact string equality from optional text normalization and record any normalization.

Swift does not natively satisfy the general Evaluate loading contract: arbitrary community Python, tensor libraries, learned scorers, tokenizer resources, and specialized statistical packages remain outside this subset. Offer an optional external Python adapter with disclosed environment requirements, or return a clear unsupported-module error. Do not claim universal parity or silently substitute a simpler scorer.

## Original synthetic acceptance cases

1. References `[2,2,5,5,5]`, predictions `[2,5,5,5,2]`: accuracy `3/5`; direct, singleton, and batches of lengths two/three agree.
2. Positive label `5` on that fixture: TP=2, FP=1, FN=1; precision, recall, F1 each `2/3`.
3. First partition contains one correct observation; second contains one correct and three wrong: global accuracy `2/5`, not the unweighted partition average `5/8`.
4. Predictions A `[7,8,8,9]`, B `[7,9,8,7]`: agreement `1/2`, independent of reference labels.
5. Reject mismatched lengths and unsupported modules; exercise documented empty/zero-division policies. Two aliased modules returning the same key retain both values. Changing a revision or preprocessing policy changes recorded provenance.

Evidence: pinned project [quick tour](https://github.com/huggingface/evaluate/blob/a5db2ad54aaeadf15c7aa1f056bc6f7bbeeb7e5f/docs/source/a_quick_tour.mdx), [evaluation types](https://github.com/huggingface/evaluate/blob/a5db2ad54aaeadf15c7aa1f056bc6f7bbeeb7e5f/docs/source/types_of_evaluations.mdx), and [evaluation considerations](https://github.com/huggingface/evaluate/blob/a5db2ad54aaeadf15c7aa1f056bc6f7bbeeb7e5f/docs/source/considerations.mdx). Some comparison-card examples are inconsistent; synthetic expectations above use independently calculated arithmetic.
