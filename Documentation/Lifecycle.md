# Cancellation and interrupted work

Both CLIs translate SIGINT and SIGTERM into Swift task cancellation, returning 130 and 143 respectively. The handler requests cancellation; numerical/file operations finish their current cooperative step, then existing checks unwind scoped model replacements and staging. A backend forward is not preempted in its middle. `Scripts/run-smollm2.sh` and `materialize-smollm2.sh` build first, then replace the shell with the actual executable so signals during model work reach Koda directly.

A signal that arrives after atomic publication cannot undo an already completed artifact. Inspect the requested output before rerunning. SIGKILL, crashes and power loss cannot execute Swift cleanup; use the staging inspection path below for abandoned directory work. These mechanisms do not provide a durability guarantee against power loss.

## Trial diagnostics

Native experiments write `configuration.json` and `intent.json` before inference. The intent records the original model hashes/path, projection, seed, trial budget and configuration fingerprint. Each completed trial is appended to `trials.jsonl` and synchronized before its progress message is emitted. Journal callbacks run after scoped model edits have been restored. An IO error aborts the operation without attempting to fail an already completed trial.

Successful runs retain those files alongside the report, acceptance decision and parameter patch. The report/acceptance/replay remain the authoritative completed result. Interrupted intent/trial files are diagnostics, not an accepted patch or a complete sampler checkpoint. A forcibly interrupted final JSONL line may be incomplete; only complete lines should be inspected. No native resume command is implemented. Rerun the frozen configuration/seed/projection into a fresh output; the independent Swift sampler separately supports programmatic checkpoint replay.

## Inspect ownership

Directory-producing operations use `.koda-stage-UUID` plus a sibling `.lease` file. The process holds an exclusive kernel file lock on the lease throughout the work. The lease records schema, identifier, operation kind, intended destination, PID and creation time. Recovery uses the lock, never an age threshold or a PID-existence guess. Lease files stay outside the eventual artifact and disappear after successful publication. If ordinary cleanup cannot remove its directory, it leaves an unlocked lease for inspection.

```sh
swift run koda staging --parent Runs
swift run koda staging --parent Models
```

The JSON result distinguishes active, abandoned, missing-directory and invalid entries. Listing changes no application artifact. A symlink lease/directory or malformed identity is ineligible for recovery. Unrecognized files and older private directory formats without leases are left alone. Small single-file JSON staging remnants are also outside directory recovery.

## Preserve abandoned files

After identifying an abandoned entry:

```sh
swift run koda recover-staging --parent Runs \
  --id .koda-stage-REPLACE-WITH-THE-EXACT-UUID \
  --output Runs/recovered-experiment
```

The command reacquires the exclusive lease lock, refuses a live owner and moves the unfinished directory to a new visible sibling. It preserves file bytes and adds a recovery receipt. Existing destinations and paths outside that parent are refused. No file is executed, no partial checkpoint is approved and no original intended destination is published. A completed-looking recovered run still needs the ordinary verifier and acceptance checks before any materialization; incomplete runs can supply their frozen configuration for a new run.

`StagingDirectory` and `StagingRecovery` are core Swift APIs independent of MLX. `CommandLineCancellation` is an explicit single-owner CLI utility; importing the library does not install process signal handlers.
