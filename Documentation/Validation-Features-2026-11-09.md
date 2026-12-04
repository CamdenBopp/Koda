# Feature exploration validation — 2026-11-09

Koda's first independent Neuronpedia-inspired feature exploration slice is implemented in Swift, including a native SwiftUI app. The isolated analyst reviewed only Neuronpedia at `a4c9e57765afc7b72c6fab6a1e3f93e45cb8f593`; the coordinator implemented from the resulting behavioral specification and first-party contracts. No upstream implementation, fixtures, hosted data, branding, assets or dependency entered Koda. The reviewed current code license is Apache-2.0, with historical MIT text and separate data/third-party caveats. [Research specification](../Research/Specs/neuronpedia.md), [provenance](../Research/Artifacts/neuronpedia-repository.json), [usage/contracts](FeatureExplorer.md) and [measurement JSON](Validation-Features-2026-11-09.json) accompany this record.

## Test results

On the existing 16 GB Apple silicon Mac with macOS 27.2, Xcode 27.1 and Swift 6.4:

| Command | Passing tests |
|---|---:|
| `swift test` | 78 |
| `swift test --package-path Integrations/MLX` | 45 |
| `swift test --package-path Integrations/AppleEvaluations` | 2 |
| Total | **125** |

This slice adds nine core feature tests and one native semantic-display compatibility test to the previous 115. Core tests cover opaque/source-qualified/case-sensitive identities (including `007`, `7` and symbolic keys), raw UTF-8 distinctions, deterministic ordering, canonical-equivalent literal search with retained diacritics, exact model/source restrictions, signed values and missing-row distinction, independent ReLU SAE axes/bias/oracle calculations, reconstruction-error preservation, idempotent ordered collections and notes, identity-preserving hypothesis additions, duplicate/dangling/misaligned evidence rejection, no-overwrite publication, exact source replay, plain text preservation, finite values, bounded array decoding and cancellation.

An adversarial bundle test changes a displayed activation and updates the catalog's enclosing file digest. Source replay still rejects it because the value does not match the captured coordinate. A cancelled reader rejects the operation while preserving the previously saved valid artifact. A native test verifies optional token display annotations, their bounds and decoding of historical captures that omit the new field. Existing tracing, causal, evaluation, additive editing and Apple tests remain passing.

The core CLI and packaged native app build successfully. Build/validation scripts pass `bash -n`. The native CI script now includes synthetic feature-bundle replay and bounded actual-model capture/replay. No remote CI workflow was executed, and no release/notarization claim is made.

## Real cached-model observations

Each run observes eight explicit residual coordinates over every prefix token. There is no learned SAE, automatic interpretation, search-driven site selection or intervention in these runs.

| Local ignored run | Model and site | Snapshot shape | Capture seconds | Observer/restoration max logit error | Selected scalar range |
|---|---|---|---:|---:|---|
| `Runs/features-smol-001` | SmolLM2-135M BF16, layer 1 post-attention residual | `[1,9,576]` | 0.7706 | 0 / 0 | −9.625 … 8.125 |
| `Runs/features-qwen-001` | Qwen2.5-0.5B BF16, layer 1 pre-attention residual | `[1,10,896]` | 2.2397 | 0 / 0 | −0.480469 … 0.964844 |

The SmolLM2 prompt was `The copper kettle stood beside a blue cup.`; Qwen used `A silver spoon rested next to the green bowl.`. Both are newly authored fixtures. Each capture's exact prompt, tokens, display annotations, positions, model/tokenizer hashes, quantity, layer, shape and producer are retained. Native parity evidence compares all prompt-position vocabulary rows against unmodified/restored inference. Both runs have zero explanations; the browser displays that missing-evidence state rather than inventing labels.

Both inner bundles pass fresh-process `koda check-feature-bundle`: every selected scalar is recomputed exactly from its saved snapshot and explicit coordinate. The outer manifests' capture and inner-manifest hashes were independently checked, and the snapshot payload agrees with the snapshot inside native capture.json. The inner checker does not inspect the outer native manifest or rerun inference. Capture seconds are the native capture's own elapsed measurement, including local loading and forwards; they exclude subsequent bundle writing and are not a throughput benchmark. No total-RSS measurement was made for this slice.

The synthetic bundle in `Runs/features-demo-001` contains four signed channels and four ReLU latents, plus a hand-authored untrained dictionary. It passes complete source and SAE replay. The CLI's `latent` filter returns four records, and `feature-collect` saves a separate validated catalog copy with those four ordered references and a note. The synthetic dictionary is a mathematical fixture, not evidence of meaningful learned feature decomposition.

## Native UI verification

The debug app at `Runs/KodaExplorer-003.app` was built from first-party sources and ad hoc signed. The final `Runs/KodaExplorer-004.app` rebuild includes the same UI plus the final exact UTF-8 dictionary-space binding guard; core tests and all three source bundles were rechecked, and the final app was launched and verified on the real SmolLM2 bundle. The window, layout and token heatmaps were visually inspected with native screenshot tools. Accessibility-based interaction checks observed:

1. The synthetic status, model/source identity, representation and hypothesis provenance are visible.
2. Selecting the synthetic `" blue"` token displays its ordinal 4, token ID 105 and exact signed value −2.0.
3. Filtering `latent` yields four records and selects matching latent evidence. A stale-selection issue found during this check was fixed and reverified in the next build.
4. A named collection with one selected member and an overall note was created and exported through the native save panel. The exported JSON was parsed and validated to confirm the single membership and note. Its first UI-generated filename was normalized by a local file copy to `Runs/features-ui-001.json`; the artifact content was unchanged.
5. The manual hypothesis editor accepted an explicitly provisional text label, retained `Local user · human` authorship and unspecified license, and exported it to `Runs/features-ui-hypothesis-001.json`. The saved hypothesis was parsed and found by the core CLI text filter.
6. Importing a deliberately unsupported catalog version showed a readable error and retained the prior valid catalog, including its unsaved manual hypothesis.
7. Opening the real SmolLM2 bundle displayed eight observed coordinates, signed BF16-derived values, missing explanations and the explicit source-replay status. The finished app was left showing this model evidence.

These are observed local UI checks, not a claim of automated repeatable UI coverage or a full VoiceOver audit. The macOS native app uses explicit token accessibility labels; no iOS simulator was involved.

## Scope and remaining gaps

The deliverable is a usable offline Swift feature catalog/browser and a connection to existing native observation. It does not claim Neuronpedia wire/API compatibility, universal feature-source support, a hosted data mirror, trained SAE assets, semantic embedding search, automatic explanation/scoring, live latent steering or circuit generation. The reference SAE accepts one explicit centered-ReLU contract and bounded dense matrices; larger/trained/alternate-family assets need independent format/provenance and numerical validation.

Catalog labels and observed channel correlations do not establish causal concepts. Offline residual-preserving vector arithmetic is not an installed model intervention. Source replay establishes integrity and numerical consistency of supplied artifacts, not authenticated authorship or fresh model inference. All source/model data and local `.app` bundles remain ignored artifacts under Runs/Models; the tracked JSON summary records hashes and measurements without replacing those payloads.
