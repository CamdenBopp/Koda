# SmolLM2 artifact provenance — unavailable exact identity

Status: BLOCKED. Do not treat this model identity as an approved, licensed, downloaded, or runnable artifact.

Repository requested: `mlx-community/SmolLM2-135M-Instruct-4bit`.
Repository URL: https://huggingface.co/mlx-community/SmolLM2-135M-Instruct-4bit
Checked UTC: 2026-11-08T04:42:10.062926+00:00

## Evidence

Unauthenticated HTTPS requests to all of the following exact-identity endpoints returned HTTP 401 on this check:

- https://huggingface.co/api/models/mlx-community/SmolLM2-135M-Instruct-4bit?blobs=true
- https://huggingface.co/api/models/mlx-community/SmolLM2-135M-Instruct-4bit
- https://huggingface.co/mlx-community/SmolLM2-135M-Instruct-4bit/resolve/main/config.json
- https://huggingface.co/mlx-community/SmolLM2-135M-Instruct-4bit/raw/main/README.md

The API body was `{"error":"Invalid username or password."}`; file responses said `Invalid username or password.`. These responses do not distinguish a nonexistent repository from an inaccessible private repository. Therefore existence is unverified, rather than proven absent.

## Verification results

| Requirement | Result |
| --- | --- |
| Exact repository existence | Unverified; access returned 401 |
| Exact commit SHA | Unknown |
| config model_type / architecture / dimensions | Unknown; config unavailable |
| Quantization / bit depth | Unknown; repository name alone is insufficient |
| Required / optional artifact inventory | Unknown |
| Weight total bytes | Unknown |
| Tokenizer total bytes | Unknown |
| Model card declared license | Unknown; model card unavailable |
| Copied license file | Not downloaded; availability unknown |
| SHA256 hashes | None; no artifact files downloaded |
| Actual model artifact download bytes | 0 |
| Download budget | 300,000,000 bytes maximum; not used |

Intended artifact-only destination: `~/Koda/Models/smollm2-135m-4bit`. No model directory or files were created because an immutable commit and license could not be established. No upstream Python/source files, scripts, or alternate models were downloaded or executed. Local inspection code only issued HTTP requests and wrote this report.

## Required next input

Provide access to this exact model repository or explicitly authorize another exact model identity. Once identity and license are known, pin the full commit SHA and download only the approved model/config/tokenizer/license files from commit-specific `resolve` URLs. Record byte counts and SHA256 values before any product integration. The current report is an evidence record, not permission to substitute a similarly named model.
