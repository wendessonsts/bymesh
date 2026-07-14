# Contributing to ByMesh

Thank you for helping build an open-source runtime for local, VPS, and hybrid AI inference. Contributions are welcome in code, documentation, benchmarks, testing, security review, and hardware reports.

## Before you start

Read the [README](README.md), especially the architecture, security, and validation-status sections. ByMesh currently has two important execution paths:

- `llama.cpp` RPC and tensor splitting for practical GGUF inference;
- the native BYMF Transformer/pipeline executor, which is still being expanded and benchmarked.

Please do not present an unmeasured throughput improvement as a guaranteed result. Hardware, quantization, context length, cache state, and network p95 RTT all affect performance.

## Development setup

Requirements:

- Rust stable and Cargo;
- `cmake`, `git`, and a C/C++ compiler for the automatic `llama.cpp` build;
- OpenSSH for VPS integration tests;
- an isolated test directory for models and deployment state.

```bash
git clone <REPOSITORY_URL>
cd bymesh
cargo build --release
```

Do not commit model files, credentials, VPS state, generated shards, build output, or benchmark logs. The repository `.gitignore` already covers the usual large artifacts.

## Required checks

Run these before opening a pull request:

```bash
cargo fmt --all
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo build --release
```

For changes to networking, model loading, sharding, or execution scheduling, add or update a focused test. Prefer deterministic unit tests over tests that require a live VPS.

## Contribution areas

### Runtime and execution

- improve layer/tensor placement without unsafe memory assumptions;
- keep local and RPC device ordering explicit;
- preserve compatibility with the `llama.cpp` command-line contract;
- improve BYMF frame validation, session recovery, and KV-cache handling;
- keep modules small and focused so new backends remain maintainable.

### Performance and benchmarking

Useful benchmark contributions include:

- complete command lines and hardware descriptions;
- model ID, GGUF quantization, context, prompt length, and output length;
- warm and cold results;
- p50/p95 RTT, jitter, effective bandwidth, CPU steal, and memory RSS;
- target tok/s, prompt tok/s, accepted draft tokens, and draft acceptance `α`;
- comparison against a local reference engine such as Ollama or standalone `llama.cpp`.

The benchmark must identify whether the result is local, remote, hybrid, or native BYMF. A VPS that remains at a few MB of RSS is evidence that the RPC path may not have been used.

### Documentation and examples

Documentation improvements are especially valuable for:

- new GGUF architectures and quantization types;
- one-VPS and multi-VPS deployment reports;
- GPU backend setup;
- security hardening;
- troubleshooting logs with secrets removed;
- reproducible performance reports.

Use English for public documentation and user-facing strings. Keep commands copyable and state clearly when a workflow is experimental or not yet validated.

### Hardware and network reports

You can help without changing Rust code. Run the node benchmark, record the output, and submit a report with:

```bash
./target/release/bymesh node benchmark node-01
./target/release/bymesh plan <MODEL_ID>
```

Include the region of each node, but never include IP addresses, passwords, private keys, or access tokens.

## Pull request guidance

Keep each pull request focused. A good pull request explains:

1. the problem and why it matters;
2. the design and important trade-offs;
3. how it was tested;
4. whether a live VPS or model was required;
5. any known limitations or follow-up work.

Avoid unrelated formatting churn, large generated files, and broad refactors mixed with behavior changes. Update the README or a relevant report when a command, flag, deployment requirement, or validation status changes.

## Security reports

Do not publish credentials, private keys, public VPS addresses tied to active accounts, or unredacted logs. RPC is an infrastructure protocol and must not be exposed directly to an untrusted network. For a suspected vulnerability, contact the maintainers privately before opening a public issue.

## Ways to help without coding

- reproduce the documented commands on another OS or VPS provider;
- test models from different families and quantizations;
- measure one versus multiple VPSs in the same region;
- measure draft-enabled and draft-disabled runs with the same prompt;
- review documentation for unsafe or ambiguous instructions;
- improve translations and examples;
- report failures with exact versions and sanitized logs.

Every reproducible failure report improves the planner and makes the runtime safer for the next user.
