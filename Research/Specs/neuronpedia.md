# Neuronpedia: isolated behavioral review

Repository: https://github.com/hijohnnylin/neuronpedia  
Reviewed revision: `a4c9e57765afc7b72c6fab6a1e3f93e45cb8f593`  
Review date: 2026-11-09 America/New_York (2026-11-10 UTC)  
Companion provenance: `Research/Artifacts/neuronpedia-repository.json`

This document describes externally meaningful behavior and an independently specified local Koda slice. It contains no upstream implementation, translation, copied fixtures, or detailed wire schema. The analyst inspected only this upstream repository. No checkout, upstream assets, package, dataset, or model weights were placed in Koda. Research isolation provides information separation; it is not a legal clean-room guarantee.

## Evidence and limits

“Observed” below means documented at this revision or supported by static inspection of its user-facing behavior. No Neuronpedia service was installed or executed, and no hosted response or numerical parity was validated. “Proposed” requirements are Koda design decisions independently derived from the user need, not claims of compatibility. References identify evidence so a future isolated analyst can revisit it; implementing agents should work from this report rather than open upstream source.

The GitHub connector supplied repository metadata, the exact revision, targeted documentation and files. A read-only GitHub API recursive-tree request was used for exhaustive filename discovery, and raw GitHub requests supplied exact license bytes for digests. These narrowly scoped fallbacks were needed because connector directory traversal is non-recursive and decoded text is insufficient for byte-exact provenance. There was no local checkout. No other repository, including linked dependencies, was inspected.

## License and data boundary

At the reviewed revision the root `LICENSE` is **Apache-2.0**, not MIT. Root `NOTICE` identifies Decode Research and explains that MIT applied to earlier distributions; `LICENSE-MIT` preserves that historical text and is not an alternative current license for the whole pin. The Python client and vendored Jacobian-lens area also contain Apache-2.0 license files. Root `NOTICE` records additional Apache and BSD-3-Clause material, and `apps/graph/NOTICE` records graph-specific third-party origins and MIT declarations. The recursive tree had 1,669 entries and was not truncated; the six license/notice-named files found and their SHA-256 digests are in the companion artifact. This was filename and targeted notice review, not an audit of every dependency, asset, or source header.

If actual software or assets are incorporated later, retain applicable licenses, attribution and notices, document modifications where required, and assess the particular component. This review incorporates no upstream software and alone creates no dependency or adaptation claim. Apache's trademark provision does not grant a general branding license. No separate blanket license for all hosted activation text, screenshots, fonts, logos, model weights, or datasets was established.

The pinned README separately identifies external neuron-label sources: Neuron Lens and Persona Neurons as CC BY 4.0; Model Mapper as MIT; Neuronary recipes as CC0 1.0; and Neuron Persona Library as used with authors' permission without a general license specified there. These are statements made by this repository, not independently verified grants from those other projects. External labels may retain author, source link, citation and license metadata. Dataset exports and dashboard documents are separate resources. Do not infer redistribution rights for them from the code license, or fetch/bundle them for the first slice. Model/SAE downloads may have their own licenses, gating and credential conditions.

Evidence: [root license](https://github.com/hijohnnylin/neuronpedia/blob/a4c9e57765afc7b72c6fab6a1e3f93e45cb8f593/LICENSE), [root notice](https://github.com/hijohnnylin/neuronpedia/blob/a4c9e57765afc7b72c6fab6a1e3f93e45cb8f593/NOTICE), [graph notice](https://github.com/hijohnnylin/neuronpedia/blob/a4c9e57765afc7b72c6fab6a1e3f93e45cb8f593/apps/graph/NOTICE), [README acknowledgements and setup](https://github.com/hijohnnylin/neuronpedia/blob/a4c9e57765afc7b72c6fab6a1e3f93e45cb8f593/README.md).

## Observed product behavior

### Feature identity and navigation

A feature/vector is uniquely addressed by **model identity + source identity + index**. The source usually combines the layer with a named feature family or SAE variant; one numeric layer can have many sources. Source families can be grouped into source sets and releases. The documented index is an opaque string, currently often decimal, with explicit allowance for future nonnumeric identities. Do not collapse identity to a display name, explanation, layer/index pair, or parsed integer. The documented three-part identity does not itself bind exact model-weight or SAE bytes.

“Source” is broader than “SAE”: platform capabilities include ordinary neurons and custom vectors. Optional source metadata can identify hook/site, SAE family, width and layer, but parsing a human-readable source name is not a sound universal numerical contract. A platform model identifier may differ from a model-hub repository name, and a locally supplied model can lack a hub identity. Browser and direct-jump flows let a user select the model/source and inspect a particular feature. An unavailable dashboard or explanation is a missing-evidence state, not proof the feature does not exist.

Evidence: [client identity documentation](https://github.com/hijohnnylin/neuronpedia/blob/a4c9e57765afc7b72c6fab6a1e3f93e45cb8f593/webapp-python-client/README.md), [inference model/source documentation](https://github.com/hijohnnylin/neuronpedia/blob/a4c9e57765afc7b72c6fab6a1e3f93e45cb8f593/apps/inference/README.md). Static data declarations were consulted only to clarify identity and optional evidence, not to propose a database schema.

### Activation examples and display

A feature can have multiple text examples. Each measured example associates an ordered sequence of token display strings with ordered numeric feature activations. Token boundaries, leading spaces, line breaks and special tokens matter; ordinary word splitting cannot recover them. The UI shows context around a strong token, can expand context and expose a selected token's signed value. Positive and negative activation examples are supported; a nonnegative-only assumption would lose information for some sources. A surrounding document can include unmeasured text that is shown without activation coloring.

Examples may have supplied distribution/interval information and summary statistics. Such metadata describes the producer's sampled corpus; it is not a universal activation probability. Color can be scaled within an example or across displayed examples, so color alone is not an absolute quantitative comparison. Additional optional evidence includes direct feature attribution, loss/logit contributions and attention-style source/target relations; these must not be relabeled as feature activations. Testing new text is an inference operation, distinct from browsing precomputed examples. Some dashboards are fetched from external object storage instead of the primary database.

Evidence: [activation display](https://github.com/hijohnnylin/neuronpedia/blob/a4c9e57765afc7b72c6fab6a1e3f93e45cb8f593/apps/webapp/components/activation-item.tsx), [example listing](https://github.com/hijohnnylin/neuronpedia/blob/a4c9e57765afc7b72c6fab6a1e3f93e45cb8f593/apps/webapp/components/activations-list.tsx), [selected-token evidence](https://github.com/hijohnnylin/neuronpedia/blob/a4c9e57765afc7b72c6fab6a1e3f93e45cb8f593/apps/webapp/components/activation-item-token-tooltip.tsx).

### Explanations and evidence

A feature can have zero, one, or many explanations. They may be human-authored, generated by an interpretation model, or imported from an external source. Explanation origin, contributor, generating method/model, external link, license and citation can be exposed. An explanation can concern positive or negative activation, both poles, or steering behavior; do not silently treat these as interchangeable.

An explanation is a hypothesis about behavior. Numeric scores have named methods and evaluator models, and details can expose evaluated examples and model judgments. Different scoring methods measure different things; a score is not automatically a calibrated confidence or probability of causal correctness. Preserve the method and evidence rather than presenting an unqualified percentage. Missing explanations and missing scores are explicitly visible. Generating or scoring a new explanation requires configured compute and/or model-provider services; it is separate from inspecting saved text.

Evidence: [explanation pane](https://github.com/hijohnnylin/neuronpedia/blob/a4c9e57765afc7b72c6fab6a1e3f93e45cb8f593/apps/webapp/components/panes/explanations-pane.tsx), [origin and attribution display](https://github.com/hijohnnylin/neuronpedia/blob/a4c9e57765afc7b72c6fab6a1e3f93e45cb8f593/apps/webapp/components/explanation-source.tsx), [score details](https://github.com/hijohnnylin/neuronpedia/blob/a4c9e57765afc7b72c6fab6a1e3f93e45cb8f593/apps/webapp/components/explanation-score-detail-dialog.tsx).

### Search and collections

Two distinct discovery modes matter. Explanation search finds features by semantic similarity of explanation text, scoped to combinations such as all data, release, model or selected sources. The README documents an embedding-provider API key and vector-search database extension for its default setup; a local substring filter is a useful different capability, not equivalent semantic search. Inference search runs a supplied prompt and returns activated features from supported loaded sources. Search result cards can lead back to the feature and its example evidence. Availability depends on data and loaded model/source capability.

Named lists collect feature references and can carry an overall description and a per-feature relevance note. A feature can belong to multiple lists. The platform also supports saved activation references. Account-associated edits and uploads may require an account/API key. For Koda, local persistence can supply the personal organization behavior without any online account.

Evidence: [search UI](https://github.com/hijohnnylin/neuronpedia/blob/a4c9e57765afc7b72c6fab6a1e3f93e45cb8f593/apps/webapp/components/explanations-searcher.tsx), [lists UI](https://github.com/hijohnnylin/neuronpedia/blob/a4c9e57765afc7b72c6fab6a1e3f93e45cb8f593/apps/webapp/components/panes/lists-pane.tsx), [README service requirements](https://github.com/hijohnnylin/neuronpedia/blob/a4c9e57765afc7b72c6fab6a1e3f93e45cb8f593/README.md), [client authentication documentation](https://github.com/hijohnnylin/neuronpedia/blob/a4c9e57765afc7b72c6fab6a1e3f93e45cb8f593/webapp-python-client/README.md).

### Steering, similarity and circuits

Documented inference supports obtaining one feature's activations for a prompt, searching across loaded sources, reading raw residual vectors, decoder cosine-similarity comparisons, and steering generation using SAE features or explicit custom vectors. Completion and chat are distinct user modes. Capability is model/backend/site dependent. The inference service can run without SAEs for operations that accept direct vectors; that does not make SAE feature lookup possible without SAE assets.

Graph generation is a separate operation producing prompt-dependent attribution graphs, using an installed supported attribution engine plus appropriate model and replacement-model assets. Graph UI/state can preserve selected or grouped nodes and pruned views. Existing graph viewing, graph creation and intervention execution are separate capabilities. A graph is an attribution analysis with its own assumptions, not a permanent full causal graph of a model. The project also advertises UMAP, probes, Jacobian lenses and natural-language autoencoders; these are beyond the recommended first catalog slice.

Evidence: [inference service documentation](https://github.com/hijohnnylin/neuronpedia/blob/a4c9e57765afc7b72c6fab6a1e3f93e45cb8f593/apps/inference/README.md), [graph service documentation](https://github.com/hijohnnylin/neuronpedia/blob/a4c9e57765afc7b72c6fab6a1e3f93e45cb8f593/apps/graph/README.md), [similar-feature UI](https://github.com/hijohnnylin/neuronpedia/blob/a4c9e57765afc7b72c6fab6a1e3f93e45cb8f593/apps/webapp/components/panes/cossim-pane.tsx).

### Mathematical boundary

The reviewed evidence does not establish one universal feature encoder, decoder, threshold, normalization or intervention rule across all source kinds. The current numerical engine and several attribution algorithms are external dependencies and were not inspected. This spec therefore does **not** prescribe an equation such as a universal ReLU encoder or imply that a label/index supplies a decoder vector. Do not derive or execute steering directions from catalog text or activation samples.

A future independently authored numerical integration must explicitly bind model weights, tokenizer, exact capture site and axes, source kind, SAE/decoder asset identity, dimensions, dtype, preprocessing, encoder nonlinearity, decoder orientation and scaling. It must specify token positions and additive/replacement/ablation semantics separately and measure the resulting behavior. The present slice consumes measured scalar observations only and does not claim an encoder, decoder, inference backend or weight edit.

## Recommended first independently authored Swift slice

Deliver an offline feature catalog: import a small Koda-owned document, browse/filter it, inspect token activations and explanation provenance, and organize references into durable local collections. Keep the independent model/data logic buildable with Foundation and no MLX, Python, network, model downloads, Neuronpedia account, provider key or web database. A CLI or native view may expose the same operations. All fixtures must be newly authored synthetic material or user-owned evidence, prominently labeled as such.

### Proposed semantic contract

These requirements deliberately define Koda behavior rather than mirror upstream serialization.

1. A catalog has its own stable identity and explicit format version. Feature identity is the exact ordered triple of nonempty model key, source key and opaque feature key, scoped by catalog identity for collection references. Comparing identities is case-sensitive and does not parse source names or numeric indices. Separately supplied display names, layer and kind metadata cannot change identity. Lookup distinguishes absent feature from present feature with no evidence.
2. A feature can have an optional label, a sequence of explanation observations, and a sequence of activation examples. Each explanation preserves text and a declared origin (synthetic, user, generated, external, or unknown). Optional origin details include author, method/model, evidence link, license text identifier and citation. Unknown origin/license remains unknown. No external metadata is invented, and local collection notes do not overwrite an explanation.
3. Each activation example has a local stable identity, producer description and exact ordered token strings paired one-to-one with finite signed scalar values. Concatenating token strings produces its measured text; there is no implicit separator, retokenization, Unicode normalization or special-token removal. Preserve token IDs only when explicitly supplied with a declared tokenizer identity; they are unnecessary for this display-only slice. Reject mismatched arrays rather than truncating or padding. A missing example differs from a measured example whose values are all zero.
4. Compute example minimum, maximum, largest absolute magnitude and first position attaining each extremum from the values. Empty token/value sequences are valid empty observations with absent extrema, not zero extrema. Selecting a token exposes its exact stored string, ordinal and signed numeric value through an accessible interface. Raw values remain available independently of formatting/color. Negative, positive and zero remain distinguishable without relying only on hue.
5. For a simple independent heatmap contract, use one symmetric magnitude scale for the visible feature's examples: M is the maximum absolute stored value over those examples; intensity is zero when M is zero and otherwise abs(value)/M. Use distinct positive/negative indicators and neutral zero. Display the scale and its scope. This is Koda's derived display rule, not a claim about upstream color equivalence. No NaN/infinity or division by zero may reach display.
6. Search is explicitly labeled local text filtering. Trim surrounding query whitespace and match a Unicode case-insensitive literal substring in the feature's keys, display label and explanation text. Use canonical-equivalent text matching while keeping stored text unchanged; do not remove diacritics or tokenize into words. A blank query includes all features. Apply optional exact model/source restrictions conjunctively. Order results by the identity triple using a declared deterministic binary string ordering, with no relevance score or semantic-similarity claim. Do not silently filter dense features or examples.
7. A collection has a local ID, a nonblank user-visible name, optional note and ordered unique catalog-scoped feature references with optional membership notes. Add is idempotent by reference; updating a membership note preserves its position. Remove/re-add places it at the end. Changing a feature's display label does not break membership. If a catalog is unavailable, preserve the unresolved reference and note; do not point it at another same-named feature. Collection persistence must round-trip without an account or network.
8. Validate a complete imported document before replacing the current catalog. Report readable failures and retain the prior valid state. Use existing Koda publication/lifecycle rules for persistence, with no silent overwrite of unrelated files. Untrusted strings are plain text, never executable markup. Merely importing links performs no network requests; opening a link is an explicit user action.
9. Initial independent resource ceilings: 16 MiB encoded import, 10,000 features, 100 examples per feature, 4,096 tokens per example, 1,000,000 token/value pairs across a catalog, 100 explanations per feature, 256 UTF-8 bytes per identity component, and 16 KiB UTF-8 per other individual string. Collections permit 1,000 lists and 10,000 references per list. Enforce aggregate counters and checked arithmetic before allocating expanded arrays. Limits are proposed Koda defaults, not copied service limits; changing them requires a declared format/reader policy. Reject duplicate feature/example identities and malformed version/required values, and reject nonfinite or out-of-range numbers without coercion. Future unknown format versions fail explicitly.
10. The product states which actions are available from imported observations. No control in this slice claims to test a prompt, retrieve missing examples, generate explanations, compute decoder similarity, steer a model, construct a circuit or edit weights. A source's descriptive metadata is not a live capability probe. Later integrations are optional and must provide explicit service/model capability and provenance contracts.

### Independently derived acceptance cases

Use only newly authored synthetic identifiers and token strings; the following cases are not upstream fixtures.

| Case | Expected observable result |
| --- | --- |
| `demo-model / residual-family-a / 7` and `demo-model / residual-family-b / 7` | Two distinct features; selecting either never shows the other's evidence. |
| Feature key `007` versus `7`, and `symbolic-A` | All remain distinct and addressable; no integer coercion. |
| Same triple in catalog A and catalog B | Collections preserve the catalog-qualified identity. |
| Tokens `["A", " quiet", "\n", "🌿"]`, values `[0, 2, -1, 2]` | Reconstructed text is exactly `A quiet\n🌿`; max is 2 at first ordinal 1; min is -1 at ordinal 2; selected newline retains its boundary and negative sign. |
| The preceding example plus a second example with value -4 | Feature-wide M is 4; intensities for values 2, -1, -4 are 0.5, 0.25, 1 with preserved signs. |
| All-zero values; empty observation; feature with no examples | Zero intensities without division failure; absent extrema for the empty observation; all three states remain distinguishable. |
| Duplicate feature identity, duplicate example ID, token/value length mismatch, NaN/infinity, oversized input | Import fails with a reason and leaves a previously loaded catalog intact. |
| Explanation `Orchard planning` and query `ORCHARD`; source restriction excludes its source | Text alone matches case-insensitively, then the exact source restriction excludes it. No inferred synonym result for `fruit`. |
| Precomposed and decomposed versions of `café` in query/text | Canonical-equivalent match; original stored token/text bytes survive export; query `cafe` does not remove the accent. |
| A feature with no explanation but a matching opaque key | It remains searchable and has an explicit missing-explanation state. |
| Add a feature twice, edit its membership note, rename its label, save/reopen | One membership at the original position with the edited note; label changes do not affect identity. |
| Remove membership then add it again; temporarily unload its catalog | Re-added item is last; unresolved reference is preserved and visibly unresolved while the catalog is absent. |
| Synthetic example, external explanation with no license supplied, explanation with a named score | Synthetic status remains visible; license stays unknown; method-qualified score is not converted to an unqualified confidence percentage. |
| Run the complete browse/filter/collection workflow without network or credentials | It succeeds, performs zero network calls, and makes no model-execution claim. |

Prioritize identity/validation and deterministic operations first, then token inspection and durable collections. Numerical SAE loading, live inference, semantic embeddings, online data import, vector steering and circuit generation are separate future slices requiring their own reviewed contracts and licenses. The local catalog is useful on its own and does not require any of them.
