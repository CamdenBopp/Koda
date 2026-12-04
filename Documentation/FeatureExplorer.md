# Local feature explorer

Koda now has an independent Swift feature catalog, a native SwiftUI explorer, source-replayable activation bundles and a bounded reference ReLU sparse dictionary. The implementation follows first-party requirements and the [isolated Neuronpedia behavioral review](../Research/Specs/neuronpedia.md), pinned to `a4c9e57765afc7b72c6fab6a1e3f93e45cb8f593`. The coordinator did not inspect upstream implementation. No Neuronpedia code, schemas, branding, assets, data, service or package was incorporated. This information-separation workflow does not establish a legal clean-room guarantee.

## Open the native app

From the Koda project:

```sh
swift run koda-explorer
```

The default is an explicitly **synthetic**, untrained eight-feature demonstration. It has four signed residual coordinates and four hand-authored ReLU latents; neither constitutes a learned semantic concept. The UI uses native SwiftUI controls and system symbols. No Python, MLX, model download, account, network connection or provider key is required for the browser or `KodaFeatures` library.

For a normal local app bundle, use a new output path:

```sh
./Scripts/build-explorer.sh Runs/MyKodaExplorer.app
```

The script compiles first-party code, creates an ad hoc signed debug `.app` with bundle ID `dev.koda.feature-explorer` and publishes it without replacing an existing app. It does not install into Applications or notarize a release. Open the resulting app, choose **Open**, then select a catalog JSON file or a bundle directory. The built CLI executable can also receive `--catalog PATH`.

The three-column browser provides source and collection navigation; literal local text filtering; exact feature selection; attributed explanation hypotheses; signed token heatmaps and individual token selection with exact ordinal, ID, string and value; collection creation and add/remove membership; manual hypothesis entry with author and optional license; and **Save copy** through the native file exporter. Changes to hypotheses/collections stay in the window until exported. Opening an invalid file retains the previous valid catalog. Source/filter changes reconcile selection so hidden stale features do not occupy the detail pane.

Saving a catalog copy preserves its catalog identity, records and collections. It does not package its source snapshots/dictionary automatically. Reopening plain JSON reports catalog validation only; opening a complete bundle additionally replays its source values. The browser has no network client and renders supplied strings as text. References are displayed, not fetched or opened automatically.

## Capture actual small-model coordinates

```sh
swift run --package-path Integrations/MLX koda-mlx capture-features \
  --model Models/smollm2-135m-instruct \
  --model-id HuggingFaceTB/SmolLM2-135M-Instruct \
  --source-id layer-1-post-attention-channels \
  --quantity residual.post-attention --layer 1 \
  --prompt 'The copper kettle stood beside a blue cup.' \
  --features 0,1,2,3,4,5,6,7 --output Runs/my-observed-features

swift run koda check-feature-bundle --run Runs/my-observed-features/bundle
swift run koda-explorer --catalog Runs/my-observed-features/bundle
```

This captures every prefix position at a supported true residual boundary using the existing observation-only Llama/Qwen2 adapter. The selected numerical coordinates must be sorted, unique and within the captured width. It verifies all-position disabled-observer and restored-forward parity, captures exact model/tokenizer file hashes, and leaves the model untouched. `capture.json` retains the native parity evidence and optional token display annotations; the outer manifest hashes that capture and the inner bundle manifest. The inner bundle contains catalog.json, manifest.json and its source snapshot files. `check-feature-bundle` checks the inner bundle; it does not inspect the outer native capture/parity manifest or rerun inference.

The displayed token strings are **individual token decodes**, not guaranteed byte spans or a reconstruction of the full prompt. UTF-8 fragments, special tokens and tokenizer normalization can prevent their concatenation from matching source text. The exact raw prompt and token IDs remain separate evidence; missing labels use explicit `#ID` strings. Capture supports the existing true residual pre-attention/post-attention/post-MLP boundaries, with final-layer post-MLP still unsupported. Neither a channel value nor an explanation is automatically an SAE latent or causal concept.

An optional `--dictionary FILE` selects a compatible Koda reference SAE. Its declared model/source identities, exact model artifacts, site, dimensions, parameter fingerprint and model-capture origin must match. There is no format converter, universal SAE loader or trained SAE bundled with Koda.

## Catalog and evidence contracts

`KodaFeatures` is an independent product depending only on KodaCore, KodaNumerics and KodaTracing. The umbrella `Koda` module re-exports it. The source is under Sources/KodaFeatures; SwiftUI is a separate executable target, and model execution remains in the optional MLX integration.

Catalog schema 1 uses opaque, case-sensitive UTF-8 identities `(modelID, sourceID, index)`. Feature indices such as `007`, `7` and `symbolic-A` stay distinct. An explicit optional integer `coordinate` binds numerical extraction; opaque IDs are never parsed to infer a coordinate. Source identity is independent of layer and can name distinct dictionaries at the same site. Internal stable keys encode each raw UTF-8 component unambiguously; deterministic result ordering compares model, source and feature bytes in that order.

A feature space binds model/tokenizer artifact hashes, exact residual quantity/layer, width, representation, origin and attribution. ReLU SAE spaces also bind a parameter digest. Representations in this first numerical integration are residual channels and the explicit ReLU latent family. Broader sources such as arbitrary vectors, neurons at other hooks, attention-feature dictionaries and sources with unknown provenance need separate contracts. The catalog is Koda's schema, not a Neuronpedia API or export-schema clone.

Each activation example preserves its prompt, ordered token IDs/display strings, explicitly measured token positions, finite signed values, producer, snapshot run ID and canonical snapshot SHA-256. A row absent from positions is unmeasured, not zero. A present feature with no examples/explanations remains visible and searchable. Empty measured examples are rejected by this schema; missing evidence is represented by an empty example list. ReLU latent values are nonnegative by this family's declared contract, while residual channels retain negative values.

Heatmaps use one symmetric magnitude scale M over the visible feature's examples. Zero has neutral color, positive and negative values have different colors, and unmeasured values display a dash. For nonzero values the UI applies a base tint plus intensity proportional to `abs(value)/M`; all-zero evidence is neutral. Exact signed numbers and accessible token labels remain available independently of color. The scale describes saved observations, not a probability or universal corpus distribution.

Explanations preserve text, declared author/origin method, optional reference/license/citation and explicit example references. Unknown license stays unspecified. They are hypotheses, including locally entered human labels; no automatic evaluator, explanation confidence or causal verification is implied. Adding an explanation leaves feature identity and collection membership unchanged.

Search is a Unicode canonical-equivalent, case-insensitive **literal substring** match against keys, tags and explanation text; it trims surrounding whitespace and retains diacritics. It does not tokenize the query, run a regex, retrieve synonyms or compute embeddings. Optional model/source restrictions are exact UTF-8 comparisons, combined conjunctively with collection membership. The default public limit is 100; the CLI/native browser request the full bounded 4,096 records.

Collections are embedded in one stable catalog identity. They preserve ordered unique feature references, overall notes and optional per-membership notes. Programmatic add is idempotent; changing a note preserves position; removing then re-adding places the feature last. Missing references are rejected on import. Cross-catalog/unresolved external references, account sharing and online collaboration are not implemented. Native UI creation/add/remove and catalog export persist the supported local workflow; membership-note editing is currently programmatic/JSON.

## Source replay and numerical reference

`FeatureBundle.writeNew` publishes catalog, snapshots, optional dictionaries and manifest into a fresh directory using Koda's leased staging lifecycle. No-overwrite checks, cancellation and cleanup apply. `FeatureBundle.load` checks complete source census, file digests, canonical snapshot identities and dictionary parameter fingerprints, then recomputes every saved activation from the original snapshot and explicit coordinates. Reused source IDs must retain the same prompt, tokens, positions and provenance. An altered feature value is rejected even if its enclosing catalog file hash is updated. Replay uses bounded grouped calculations, not a model load.

Integrity and self-consistency are not signatures or proof of honest inference. Token display annotations cannot be independently decoded without their tokenizer, and the inner bundle checker does not verify them against a live tokenizer. Native capture creates those annotations from the hashed local tokenizer and separately measures observer/restoration parity.

`SparseDictionary` is a small independently authored **reference** SAE, with explicit axes and preprocessing:

```text
encoder[latent,input], decoder[input,latent]
z = ReLU(encoder · (x − decoderBias) + encoderBias)
x̂ = decoder · z + decoderBias
offline replacement: x′ = x + decoder[:,j] · (requestedValue − z[j])
```

The replacement preserves the original reconstruction error; it does not replace x with its lossy reconstruction. This is offline vector math only. It never installs a residual hook, steers native generation, edits weights or makes generic semantic snapshots writable. The declared parameter digest includes the versioned preprocessing contract and all matrices/biases. This is a Koda mathematical contract, not an equation extracted from Neuronpedia or a promise to load every SAE family.

The demo's dictionary and text are newly authored, not trained weights or borrowed datasets. Public encode/decode/replacement methods and selected-row encoding validate axes, parameter identity and finiteness. Selected-row batching avoids materializing all latent columns for every token.

## Bounds and CLI

Catalogs have a 16 MiB encoded limit, up to 32 spaces, 4,096 features, 64 examples/feature, 256 tokens/example, 262,144 total token observations, 32 explanations/feature, 32 tags/feature and 256 collections. Identities are at most 256 UTF-8 bytes; prompt text is at most 16 KiB; most other text has smaller declared bounds. Key nested arrays are checked while decoding, before expanded arrays are admitted. Source snapshots retain the existing 8 MiB Float32 value budget. Reference encoder and decoder each contain at most 1,048,576 elements. Selected-row reference work is limited to 67,108,864 multiply-accumulates per call; bundle replay is limited to 268,435,456. A bundle has at most 64 snapshots, 32 dictionaries and 80 MiB of catalog/source content, with individual reads bounded. These component limits are not total RSS guarantees.

```sh
swift run koda feature-demo --output Runs/my-feature-demo
swift run koda feature-search --catalog Runs/my-feature-demo/catalog.json --query latent
swift run koda feature-collect --catalog Runs/my-feature-demo/catalog.json \
  --query latent --name 'Latents to review' --note 'Synthetic fixture only' \
  --output Runs/my-feature-collection.json
swift run koda check-feature-bundle --run Runs/my-feature-demo
```

All commands are local. CLI exports require new paths. Native **Save copy** uses the normal OS file exporter, where replacement of an existing file is an explicit user action through its save panel. Core and CLI serialization do not silently overwrite an existing artifact.

## Remaining platform work

A separate [read-only J-space path](JSpace.md) now fits and inspects model-bound Jacobian lenses. The same native app opens those readouts in a dedicated view with ordinary-lens and actual-output controls; it does not reinterpret vocabulary logits as SAE activations.

This is the first usable Swift-native feature exploration slice, not full Neuronpedia parity. Hosted data import/API compatibility, scalable on-disk indexing, trained SAE asset acquisition/conversion, alternate nonlinearities/normalization, semantic embedding search, automatic explanation/scoring providers, latent steering with candidate generation and restoration, decoder similarity, circuit/attribution graph creation and multi-user services remain separate work. None is presented as an available control in the browser. Existing Koda weight editing and causal experiments stay separate until explicit feature-to-intervention provenance and numerical contracts connect them.

See [validation](Validation-Features-2026-11-09.md) for real captures, UI checks, test counts and limitations. No upstream data license is inferred from Neuronpedia's Apache-2.0 code license.
