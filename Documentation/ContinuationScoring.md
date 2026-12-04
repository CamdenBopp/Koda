# Full-continuation evaluation

New configurations default to `scoringMode: "fullContinuation"` with `maximumContinuationTokens: 32`. Explicit `firstToken` mode remains available. Historical configurations without these fields preserve first-token semantics and omit the fields when re-encoded, preserving canonical fingerprints.

Read-only scoring does not require a projection or optimization:

```sh
swift run --package-path Integrations/MLX koda-mlx evaluate \
  --model Models/smollm2-135m-instruct \
  --config Examples/continuation-phrases.json \
  --output Runs/my-evaluation.json
```

The read-only command currently reuses the experiment configuration/data format. It performs no activation extraction, edit or search, but still validates that configuration and its split identities. A minimal generic evaluation-suite API remains future work.

The same configuration works in the complete edit pipeline:

```sh
./Scripts/run-smollm2.sh Runs/my-full-search 16 Examples/continuation-phrases.json
```

## Teacher forcing

Tokenize the prefix and the prefix-plus-continuation with the same special-token policy. The latter must preserve the former exactly. For prefix `p` and continuation targets `[t0, ..., tn]`, input is `p + [t0, ..., t(n-1)]`. Target `ti` is scored at position `p.count - 1 + i` in the regular full-position model output. The final target is never part of its own input. Prefix positions are not scored.

No truncation is performed. Full-mode continuations exceeding the configured bound fail with the case ID. The maximum configurable continuation bound is 128; prefixes remain bounded to 256. Each pass is unpadded and batch size one. Special tokens are those produced by the tokenizer's explicit `addSpecialTokens: true` behavior; the scorer does not separately append/remove EOS. These exact token IDs are part of the result.

All target positions use the original gold history, even when the model would prefer another token. This is conditional likelihood, not sampled answer quality. Whole-sequence greedy match means every target is an argmax under its gold prefix; it is not a semantic correctness judge or a tool-calling test.

## Metrics

For each case:

- Total NLL is the sum of target negative log probabilities.
- Mean NLL divides that sum by the number of scored target tokens.
- Forward KL compares original and candidate full-vocabulary distributions at identical gold-prefix positions, then averages across target positions.
- Greedy match requires all target IDs to match the corresponding top-token predictions.

Search minimizes an **equal-case mean** of case mean NLL plus the configured divergence weight times case mean KL. Policy NLL/KL checks use the same equal-case weighting; accuracy checks use whole-continuation greedy match in full mode. Longer answers do not automatically dominate search.

Corpus summaries separately report total tokens/NLL, token-weighted mean NLL, `exp(total NLL / total tokens)` perplexity, equal-case mean NLL/KL, token-weighted KL, sequence greedy accuracy and token accuracy. Corpus perplexity is not the mean of per-case perplexities. Unrepresentable perplexity is omitted while finite log/NLL metrics remain available. Tokenization and scoring policy must match for direct perplexity comparisons.

`NativeRecord.continuation` contains every target, per-token NLL/KL and predictions plus validated summaries. The legacy singular `expectedNextToken`, `baselineTopToken` and `candidateTopToken` fields still describe the first target. `baselineNLL`, `candidateNLL` and `forwardKL` describe the case's current scoring mode: token means over the full continuation, or one position in first-token mode. Use `scoredTokenCount`, `baselineGreedyMatch` and `candidateGreedyMatch` rather than inferring full-sequence accuracy from the singular fields.

## Integrity and resources

New experiment reports use schema 4. Schemas 2/3 remain replayable in their historical first-token mode. Replay and full-checkpoint materialization compare individual token metrics and predictions, not merely averages that could hide offsetting errors. Corpus summaries are checked against token evidence. Output JSON is staged and atomically published without overwriting an existing result.

The 256 MiB baseline cache budget now counts **scored token positions**, not just cases. Each forward logit tensor is also limited to 256 MiB. These limits exclude other model/device working memory; no process-wide memory guarantee is implied. Oversized work fails explicitly without dropping cases or truncating targets. Disk-backed baseline caching is not implemented.

The raw-input scorer does not add chat-template rendering, perform autoregressive generation, pad/batch mixed-length inputs or execute tools. Those are separate evaluation capabilities. See [observed validation](Validation-Continuation.md).
