# Pre-registration record — Balipara / Kaziranga evaluation

Frozen at repository commit **947053c7c1b084e488ef8de83ccfabe37f065dbb** (branch main, committed 2026-10-27T02:36Z), before any Kaziranga image has been seen.
A git tag `prereg-balipara-v1` was created locally at that commit, but the repository host refused the tag push (HTTP 403), so the commit hash below is the
authoritative timestamp (commit history is public and immutable on `main`).

| frozen file | sha256 |
|---|---|
| experiments/DATA_PROTOCOL.md | be43e17c62309d36a585375a1f969b249822ddac9830217fbe3e3c6e8c775def |
| experiments/phase4_run.py | 94401c96dab5392fb99d76499a565e03f09d15700d9b7c05e54bb38050797c1f |
| experiments/finetune_gpu.py | b12f593410d3673ad3a570c7c019e82fa952731b6c64b59b24292eb6f8ce8960 |

Verify: `git show 947053c7c1b084e488ef8de83ccfabe37f065dbb:experiments/DATA_PROTOCOL.md | sha256sum` must equal the value above.
What is frozen: the splits rule (30 % of stations, seed 42, stratified by habitat), the systems S1–S4, outcomes P1–P3 with their definitions, the exclusion rule for
unidentifiable images, the rule that no threshold/temperature/hyper-parameter is tuned on test stations, and the analysis code.
Any later change = a new record in this file with the reason (deviation log below).

## Deviation log
(none yet)
