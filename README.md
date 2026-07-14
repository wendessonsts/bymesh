# ByMesh Runtime

Distributed Rust runtime for running GGUF models on a local computer, a VPS, or both at the same time.

ByMesh keeps the model on the local computer, creates a secure SSH tunnel to the VPS, and starts `llama-server` with RPC support. `llama.cpp` distributes tensors across the devices; the VPS does not require a manually uploaded model copy.

## Current status

The hybrid path was validated with Qwen3-30B-A3B Q6_K on an Apple Silicon Mac and a Hostinger KVM4. Warm measurements ranged from 11 to 14 tokens/s, depending on the run and network conditions. The VPS reached approximately 7.8 GB RSS in `ggml-rpc-server` and participated in generation.

See the detailed report in [QWEN3_30B_BENCHMARK_REPORT.md](QWEN3_30B_BENCHMARK_REPORT.md).

## Architecture

```text
Application / curl
        |
        v
ByMesh Edge local :11435
        |
        v
llama-server local
  - local device: MTL0, CUDA0, Vulkan, etc.
  - remote device: RPC0
        |
        | SSH loopback tunnel
        v
ggml-rpc-server on the VPS :50052
```

Hybrid mode splits weights; it is not merely an HTTP request to a model running entirely on the VPS. The Mac and VPS load parts of the same GGUF and participate in the computation. The network carries tensors, activations, and RPC operations, so RTT, bandwidth, and stability directly affect tokens per second.

## Requirements

### Local computer

- macOS, Linux, or Windows with Rust and Cargo;
- enough memory for the local model portion and KV cache;
- `cmake`, `git`, and a C/C++ compiler for the first automatic `llama.cpp` build;
- on Apple Silicon, Metal is detected automatically;
- for CUDA/Vulkan, `llama.cpp` must be built with the corresponding backend.

### VPS

- Linux x86_64;
- SSH access with a user that can use `sudo`;
- `cmake`, `g++`, `git`, and `pkg-config` can be installed automatically by ByMesh;
- enough memory for the remote portion, RPC cache, and KV cache;
- no RPC port needs to be exposed to the Internet: ByMesh uses an SSH tunnel.

## Build ByMesh

```bash
git clone <REPOSITORY_URL>
cd bymesh
cargo build --release

export BYMESH_HOME="$PWD/.bymesh"
./target/release/bymesh init
```

The main binaries are `target/release/bymesh` and `target/release/bymesh-worker`.

## Configure a VPS

Bootstrap registers the VPS and installs the Worker. Then `engine install` automatically builds and installs `ggml-rpc-server` on the VPS and the local RPC-enabled `llama-server`.

```bash
export BYMESH_HOME="$PWD/.bymesh"

./target/release/bymesh node add root@203.0.113.10 \
  --worker-binary ./target/release/bymesh-worker

./target/release/bymesh engine install --node node-01
./target/release/bymesh node benchmark node-01
./target/release/bymesh node list
```

An explicit SSH key can also be supplied:

```bash
./target/release/bymesh node add user@203.0.113.10 \
  --ssh-key ~/.ssh/id_ed25519 \
  --worker-binary ./target/release/bymesh-worker
```

Provisioning creates the `bymesh-rpc.service`, uses the `bymesh` user, keeps RPC on loopback, and enables automatic restart.

VPS verification:

```bash
ssh user@203.0.113.10 'systemctl is-active bymesh-rpc'
ssh user@203.0.113.10 'free -h'
ssh user@203.0.113.10 'systemctl status bymesh-rpc --no-pager'
```

Do not expose port `50052` directly. `llama.cpp` RPC is an infrastructure protocol; the SSH tunnel is the default secure transport.

## Add a model

The model must be a GGUF compatible with the installed `llama.cpp` version. The ByMesh ID is independent of the file name.

### 1. Inspect the file

```bash
./target/release/bymesh model inspect \
  --file ./models/Qwen3-30B-A3B-Q6_K.gguf
```

Check architecture, layer count, parameters, context, and tensor bytes.

### 2. Register the model

```bash
./target/release/bymesh model pull qwen3-30b-a3b-q6 \
  --file ./models/Qwen3-30B-A3B-Q6_K.gguf \
  --context 2048 \
  --quantization-bits 6
```

The command creates:

```text
$BYMESH_HOME/models/qwen3-30b-a3b-q6/manifest.json
$BYMESH_HOME/models/qwen3-30b-a3b-q6/weights.gguf
```

### 3. View the plan

```bash
./target/release/bymesh plan qwen3-30b-a3b-q6
```

The plan considers memory, actual bytes per layer, MoE activity, RTT, bandwidth, and registered benchmarks.

### Other models

Repeat the same flow with any other GGUF:

```bash
./target/release/bymesh model inspect --file ./models/llama-3.1-8b-q4.gguf
./target/release/bymesh model pull llama-3.1-8b-q4 \
  --file ./models/llama-3.1-8b-q4.gguf \
  --context 4096 \
  --quantization-bits 4
./target/release/bymesh plan llama-3.1-8b-q4
```

Practical rules:

- Q4 uses less memory and is usually the first choice for small machines;
- Q6 preserves more quality but requires more memory and bandwidth;
- MoE models may activate relatively few parameters per token, but total weights still need to be distributed;
- total tensor bytes must fit within the safe combined local and remote memory;
- lower `--context` when KV cache uses too much memory.

## Run local + VPS

### Automatic mode

ByMesh chooses local, hybrid, or VPS execution according to the plan and available measurements:

```bash
./target/release/bymesh run qwen3-30b-a3b-q6 \
  --local-model "$BYMESH_HOME/models/qwen3-30b-a3b-q6/weights.gguf" \
  --rpc-node node-01 \
  --mode auto \
  --bind 127.0.0.1:11435
```

### Force hybrid mode

Use this when the model does not fit on either side alone:

```bash
./target/release/bymesh run qwen3-30b-a3b-q6 \
  --local-model "$BYMESH_HOME/models/qwen3-30b-a3b-q6/weights.gguf" \
  --rpc-node node-01 \
  --mode hybrid \
  --bind 127.0.0.1:11435
```

ByMesh discovers local and remote devices, places the local device before `RPC0`, limits context using the manifest, and starts layer offload. Automatic splitting reserves headroom for buffers and KV cache.

### Set the local/VPS percentage

Use `--local-percent` in hybrid mode. The value is the percentage of weights kept on the local computer; the remainder goes to the VPS.

```bash
# 65% on the Mac, 35% on the VPS
./target/release/bymesh run qwen3-30b-a3b-q6 \
  --local-model "$BYMESH_HOME/models/qwen3-30b-a3b-q6/weights.gguf" \
  --rpc-node node-01 \
  --mode hybrid \
  --local-percent 65 \
  --bind 127.0.0.1:11435
```

Examples:

```text
--local-percent 70  => 70% local / 30% VPS
--local-percent 65  => 65% local / 35% VPS
--local-percent 50  => 50% local / 50% VPS
```

The accepted range is 1 to 99. With multiple VPSs, the remaining remote portion is distributed across nodes according to registered memory. The percentage refers to weight bytes, not layer count.

Recommendation for a 16 GB VPS:

- start with 65/35 or 70/30;
- avoid 50/50 until it has been measured because RPC has memory overhead;
- lower context to 2048 or 1024 if OOM occurs;
- use `htop` and `free -h` on the VPS during the first load.

The boot log reports the effective split:

```text
Weight split: local computer 65.0% | VPS(s) 35.0%
```

### VPS-only mode

```bash
./target/release/bymesh run qwen3-30b-a3b-q6 \
  --local-model "$BYMESH_HOME/models/qwen3-30b-a3b-q6/weights.gguf" \
  --rpc-node node-01 \
  --mode remote
```

Use this only when the model safely fits on the VPS. Otherwise loading can fail.

## Use the OpenAI-compatible API

With the process running:

```bash
curl -s http://127.0.0.1:11435/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3-30b-a3b-q6",
    "messages": [
      {
        "role": "user",
        "content": "/no_think Explain hybrid computing in English."
      }
    ],
    "temperature": 0.7,
    "max_tokens": 128
  }'
```

To print only the text, pipe the response through `jq`:

```bash
... | jq -r '.choices[0].message.content'
```

Health check:

```bash
curl http://127.0.0.1:11435/health
```

## Benchmark

VPS network and memory benchmark:

```bash
./target/release/bymesh node benchmark node-01
```

Real generation benchmark through the hybrid endpoint:

```bash
./target/release/bymesh benchmark \
  --model-id qwen3-30b-a3b-q6 \
  --endpoint http://127.0.0.1:11435 \
  --engine llama.cpp-hybrid \
  --prompt '/no_think Write a detailed explanation of hybrid computing.' \
  --max-tokens 128
```

The `tok/s` field uses `timings.predicted_per_second` from `llama-server` when available, or total elapsed time as a fallback. Milliseconds cover the complete request and may include prompt evaluation.

To calibrate automatic mode for a node:

```bash
./target/release/bymesh node engine-benchmark node-01 \
  --model-id qwen3-30b-a3b-q6 \
  --engine llama.cpp
```

The reproducible project report is [QWEN3_30B_BENCHMARK_REPORT.md](QWEN3_30B_BENCHMARK_REPORT.md).

## Monitoring and troubleshooting

### VPS memory does not increase

Check:

```bash
ssh user@vps 'free -h'
ssh user@vps 'ps -eo pid,%cpu,%mem,rss,cmd | grep [g]gml-rpc-server'
ssh user@vps 'systemctl status bymesh-rpc --no-pager'
```

If RPC uses only a few MB, inspect the `llama-server` arguments on the Mac. A hybrid process must include `--rpc`, `--tensor-split`, `--device ... RPC0`, and `--n-gpu-layers all`.

### VPS OOM

1. reduce the remote percentage by increasing `--local-percent`;
2. reduce `--context` in `model pull`;
3. reduce engine slots/context if the deployment exposes that option;
4. use Q4 instead of Q6;
5. increase VPS memory.

### Mac OOM

1. increase the remote percentage if the VPS can handle it;
2. reduce context;
3. use a smaller quantization;
4. close applications that use unified memory;
5. confirm that ByMesh placed the local device before `RPC0`.

### Endpoint does not start

```bash
./target/release/bymesh doctor
./target/release/bymesh node list
ssh user@vps 'systemctl is-active bymesh-rpc'
```

The first load is slower because tensors are transferred and allocated. The RPC cache reduces startup cost on later runs.

## VPS selection and topology

The best VPS is not necessarily the one with the largest advertised network port. Hybrid decoding is usually limited by CPU memory bandwidth, available RAM, RPC overhead, and round-trip latency.

### What to prioritize

1. **Location and RTT:** keep the Mac and all VPSs in the same region whenever possible. A stable 5–20 ms p95 RTT is more valuable for interactive decoding than a very large port with 100+ ms RTT.
2. **RAM headroom:** reserve memory for the RPC process, allocator fragmentation, KV cache, operating system, and concurrent requests. Do not plan against 100% of advertised RAM.
3. **vCPU and memory bandwidth:** CPU-only RPC reads model weights repeatedly. More vCPUs help, but measured memory bandwidth and sustained CPU performance matter more than the headline vCPU count.
4. **Stable network:** packet loss, jitter, and CPU steal time can be more damaging than a lower peak bandwidth.
5. **Private networking:** when available, use a private network between VPSs and keep public RPC ports closed.

### Practical profiles

| VPS profile | Recommended use | Guidance |
|---|---|---|
| 4 vCPU / 16 GB RAM | small GGUFs or a conservative remote slice | start around 25–35% remote weights; measure before increasing |
| 8 vCPU / 24–32 GB RAM | larger hybrid models and one RPC stage | a good CPU-only starting point for 20–35B-class experiments |
| 16+ vCPU / 48+ GB RAM | large CPU-only models or multiple users | still validate memory bandwidth and p95 RTT |
| VPS with GPU | latency-sensitive or high-throughput serving | use a compatible `llama.cpp` backend and benchmark the complete path |

The Hostinger KVM4 used in the project report has 4 vCPU and 16 GB RAM. It successfully participated in the Qwen3-30B-A3B Q6 hybrid run, but it is a capacity-oriented test node, not a 40 tok/s guarantee.

### One VPS versus multiple VPSs

One VPS is the recommended first deployment because it keeps the topology simple and creates only one PC↔VPS boundary. Multiple VPSs can increase total capacity, but they do not create one shared RAM pool and they add more network boundaries.

Use multiple VPSs when:

- the model does not fit safely across the local computer and one VPS;
- the nodes are in the same low-latency region or private network;
- each additional stage has enough RAM for its own weights, buffers, and KV state;
- the workload benefits from capacity more than it needs the lowest possible interactive latency.

Avoid spreading one decode path across distant regions. A node in another continent can make every synchronized stage slower even when its bandwidth is excellent.

## Configure multiple VPSs

Register and provision each node independently. The CLI repeats the SSH bootstrap, service installation, and benchmark for each node:

```bash
export BYMESH_HOME="$PWD/.bymesh"

./target/release/bymesh node add user@10.0.0.11 \
  --ssh-key ~/.ssh/id_ed25519 \
  --worker-binary ./target/release/bymesh-worker
./target/release/bymesh node add user@10.0.0.12 \
  --ssh-key ~/.ssh/id_ed25519 \
  --worker-binary ./target/release/bymesh-worker

./target/release/bymesh engine install --node node-01
./target/release/bymesh engine install --node node-02

./target/release/bymesh node benchmark node-01
./target/release/bymesh node benchmark node-02
./target/release/bymesh node list
```

Run the GGUF through several RPC nodes with a comma-separated list:

```bash
./target/release/bymesh run qwen3-30b-a3b-q6 \
  --local-model "$BYMESH_HOME/models/qwen3-30b-a3b-q6/weights.gguf" \
  --rpc-nodes node-01,node-02 \
  --mode hybrid \
  --local-percent 55 \
  --bind 127.0.0.1:11435
```

In this configuration:

- the local computer receives the first tensor-split portion;
- the remaining 45% is distributed across the selected VPSs;
- remote portions are weighted by registered RAM when hardware data is available;
- ByMesh creates and owns the SSH tunnels automatically;
- RPC remains behind the tunnels instead of being exposed publicly;
- node order is selected using the registered RTT measurements.

The effective split is printed during startup. For example:

```text
Weight split: Local computer 55.0% | VPS(s) 45.0%
```

This percentage is a weight-byte budget, not a promise that exactly 55% of layers will run locally. `llama.cpp` assigns tensors according to device capacity and its own allocator constraints.

### Native BYMF multi-VPS path

The native executor uses BYMF shards and a layer pipeline. Prepare and distribute model shards before starting it:

```bash
./target/release/bymesh model pack qwen3-30b-a3b-q6
./target/release/bymesh model distribute qwen3-30b-a3b-q6 --node node-01
./target/release/bymesh model distribute qwen3-30b-a3b-q6 --node node-02

./target/release/bymesh run qwen3-30b-a3b-q6 \
  --native \
  --rpc-nodes node-01,node-02 \
  --bind 127.0.0.1:11435
```

The native path is designed around contiguous layer ranges and persistent stage sessions. It is different from the `llama.cpp` tensor split and does not use `--local-percent`.

**Important validation status:** the one-local-computer + one-VPS `llama.cpp` path is validated in [QWEN3_30B_BENCHMARK_REPORT.md](QWEN3_30B_BENCHMARK_REPORT.md). End-to-end multi-VPS generation, production load balancing, and native BYMF multi-VPS throughput were not completed in the current validation cycle. The commands above document the intended workflow and should be treated as an experimental path until benchmark evidence is added.

### Multi-VPS monitoring

Monitor every node while loading and generating:

```bash
for host in 10.0.0.11 10.0.0.12; do
  echo "--- $host ---"
  ssh user@$host 'free -h; ps -eo pid,%cpu,%mem,rss,cmd | grep [g]gml-rpc-server'
done
```

If one node is full while another is nearly idle, inspect the registered hardware data and the generated tensor split. Increasing a node's advertised RAM does not increase its physical capacity; fix the registration or use an explicit safer split.

## Draft and speculative decoding status

ByMesh exposes draft configuration through `--draft-model`, `--draft-endpoint`, and `--draft-tokens`. A draft can propose tokens locally while the target model verifies them in batches, which is intended to amortize WAN latency.

Example configuration:

```bash
./target/release/bymesh run qwen3-30b-a3b-q6 \
  --local-model "$BYMESH_HOME/models/qwen3-30b-a3b-q6/weights.gguf" \
  --rpc-node node-01 \
  --mode hybrid \
  --draft-model "$BYMESH_HOME/models/qwen3-0.6b-q4.gguf" \
  --draft-tokens 3
```

The target and draft must use compatible tokenization and an engine-supported architecture. A same-family Qwen3 draft is the safest starting point for a Qwen3 target. LFM2.5-Thinking 1.2B is available through Ollama, but it was not compatible with the tested Qwen3 speculative path in `llama.cpp`; it should not be used there as if it were a drop-in draft.

**Measured draft status:** the Qwen3 0.6B draft was active and reported acceptance metrics, but it reduced this setup from 11.14 tok/s without draft to 1.03 tok/s through the complete ByMesh benchmark (`K=3`; direct engine measurements were 1.07 tok/s with `K=3` and 0.98 tok/s with `K=8`). Do not interpret draft flags as a performance guarantee. Every deployment must record target tok/s, accepted tokens, acceptance rate `α`, draft time, verification time, and p95 RTT for the same prompt and context. See [QWEN3_30B_BENCHMARK_REPORT.md](QWEN3_30B_BENCHMARK_REPORT.md).

## Operating a shared deployment

For a personal or team deployment:

1. keep the ByMesh CLI and `bymesh-worker` versions identical on all nodes;
2. use a dedicated VPS user and SSH key;
3. keep RPC bound to loopback or a private interface;
4. expose only the local ByMesh HTTP endpoint to trusted clients;
5. monitor RAM, CPU steal, network RTT, and disk space;
6. benchmark after changing the model, quantization, context, VPS, or region;
7. stop unused nodes to avoid unnecessary resource usage;
8. keep model manifests and shard checksums together with deployment records.

The current endpoint is intentionally local (`127.0.0.1`). If a team needs remote clients, put an authenticated reverse proxy or private network in front of ByMesh; do not expose the unauthenticated development endpoint directly to the Internet.

## Development tests

```bash
cargo fmt --all
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo build --release
```

The native BYMF executor runs with `--native`. The `llama.cpp` path is the recommended adapter for large GGUF models and hybrid RPC execution.

## Security

- prefer SSH keys over passwords;
- do not publish VPS port `50052`;
- keep RPC behind the SSH tunnel;
- use the dedicated `bymesh` service user;
- do not put credentials in scripts or in the README;
- in production, use a firewall, system updates, and key rotation.

## License and references

See [LICENSE](LICENSE), [CONTRIBUTING.md](CONTRIBUTING.md), and [REFERENCES.md](REFERENCES.md). Latency, memory, and the 40 tokens/s target calculations are in [CALCULATIONS_40TPS.md](CALCULATIONS_40TPS.md).
