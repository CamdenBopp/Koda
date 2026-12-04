# Lifecycle and fresh-setup validation — 2026-11-08

Final automated result: **68 tests passed** — 40 core/edit/serialization tests, seven independent evaluation tests, and 21 optional native tests. New staging tests verify active-owner refusal, lease-free successful publication, preserved abandoned bytes and receipts, rejected outside/existing/unsafe destinations, symlink protection, ignored unrelated files and cancelled publication cleanup. Native tests additionally cover model-directory aliases before enumeration and artifact hashing.

## Actual interruption

- A native 100-trial full-continuation search was interrupted with SIGINT after its first completed trial. It logged cooperative cancellation, exited **130**, produced no requested final directory and removed private work.
- A 1,000-trial synthetic reference was interrupted with SIGTERM. It logged cancellation, exited **143** and published no final directory.
- The final `Scripts/run-smollm2.sh` was allowed to reach `Trial 1/100` before SIGTERM. It logged cancellation, exited **143** and left both the requested output and leased staging list empty. This checks the helper's actual executable handoff, after compilation.
- A live native search was listed as **active**. An attempted recovery in another CLI process failed with exit **1** and the live-owner diagnostic, preserving the running directory. SIGKILL then exited **137**; the same kernel lease became **abandoned**. Recovery preserved the unfinished directory separately, with frozen intent/configuration and **one complete synced trial record**, plus a receipt. No final report, accepted patch or original intended output was published. Evidence: `Runs/recovered-journal-001`; earlier recovery mechanics also exercised `Runs/recovered-kill-001`.

Ordinary interruption tests used the real pinned SmolLM2 model and actual model search. Scoped module restoration is additionally tested on dense/quantized fixtures after throws/cancellation. Process death discards model memory; original checkpoint files are separately verified rather than claiming in-process restoration after SIGKILL.

## Publication regression

The accepted legacy `Runs/baked-expanded-001` was materialized through the new leased staging implementation into `Models/lifecycle-materialized-001`. **272 tensors** were verified and the reopened complete checkpoint's candidate NLL error was **0**. No lease/private staging files entered the published model. Legacy replay/acceptance and attribution were preserved. The initial build ran concurrently with fresh-build validation, so that script's wall time is not a steady-state performance measurement.

`Runs/final-platform-smoke-001` completed a fresh four-trial native run with the final code. All four proposals were validation-ineligible, so it correctly retained strength **0**, accepted the unchanged baseline and restored with logit error **0**. The synced trial records exactly matched the report, and frozen model/configuration fingerprints matched. Independent verification in `Runs/final-platform-smoke-replay-001.json` reported matching recorded scores and the same acceptance decision. This final control demonstrates policy/journal/publication/replay behavior, not an improvement claim; the nonzero edited-model evidence is the separate accepted legacy materialization above.

## Fresh directory

The first-party project was copied to `/tmp/koda-fresh-M7cXzd`, excluding `.git`, build directories, models and runs. Bootstrap installed only external source-cache symlinks. Both packages built and tested there, without reusing the original build outputs. The first full native dependency build completed in about 115 seconds under concurrent local work; this is an observation, not a build-time guarantee.

This check exposed a real macOS Foundation failure when enumerating a model directory through a symlink. Input model paths are now normalized before enumeration/loading, with a regression test. The corrected first-party sources were synchronized into the fresh directory; its final run passed all **68 tests**. The pinned model was provided as an explicit symlink to the existing local cache; all seven downloader checksums passed. This verifies cached setup, not a new network download.

The freshly built executable then loaded that alias and ran the independent twelve-case suite. All **46 token comparisons**, metric observations, summaries, suite/subject/metric definitions and specification fingerprint matched `Runs/independent-suite-002.json` exactly. Every checkout/repository symlink in both fresh packages resolved outside the copied project.

The resulting fresh-build report is also retained at `Runs/fresh-build-suite-001.json` independently of the temporary build directory.

Bootstrap was repeated successfully. An inside-project source cache and a populated real checkout directory both failed with exit **1**, while the sentinel in the populated directory remained unchanged. Existing source storage was not replaced.

## Failures and limits

Unknown suite fields, duplicate IDs and overlong continuations were exercised through the native CLI: each produced its specific diagnostic, exited **1** and published no requested report. Existing unit tests cover corrupt artifacts, cancellation, nonfinite metrics, unsafe tensor ranges and no-overwrite publication at their respective boundaries.

Cancellation remains cooperative during backend operations. Directory recovery preserves interrupted work for inspection; native automatic resume and power-loss durability are outside this implementation. Older unleased remnants are not automatically removed. See [lifecycle contracts](Lifecycle.md) and [setup](Setup.md).
