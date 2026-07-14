# Hybrid benchmark report — Qwen3-30B-A3B Q6

## Executive summary

The test validated real hybrid computation between a Mac and a VPS. The VPS was not merely an HTTP server: `ggml-rpc-server` held approximately 7.8 GB RSS and participated in generation through RPC.

The best warm measurements in this run ranged from 11.21 to 14.47 tokens/s. The median of the three measurements was 13.92 tokens/s. The 40 tokens/s target was not reached with this hardware and network combination.

## Environment

### Model

| Item | Value |
|---|---:|
| ByMesh ID | `qwen3-30b-a3b-q6` |
| Architecture | `qwen3moe` |
| Total parameters | 30,532,122,624 |
| Layers | 48 |
| Tensors | 25,086,562,304 bytes |
| Q6 file | approximately 25.1 GB |
| File context | 40,960 |
| Context used in test | 2,048 |

### Computers

| Resource | Mac | VPS |
|---|---:|---:|
| Detected CPU | 12 logical vCPUs | 4 vCPU |
| Registered RAM | 25.77 GB | 16.77 GB |
| Device | Apple M4 Pro / `MTL0` | RPC CPU / `RPC0` |
| Transport | local | SSH loopback + RPC |

### Measured network

Measured with `bymesh node benchmark node-01`:

| Metric | Result |
|---|---:|
| VPS memory bandwidth | 14.98 GB/s |
| Effective network bandwidth | 208.1 Mbps |
| RTT p50 | 14.7 ms |
| RTT p95 | 87.4 ms |
| Jitter | 12.9 ms |

The high p95 explains part of the variation between requests. During interactive generation, network cost appears in every RPC operation synchronization.

## Weight split

### Safe automatic split

The planner calculated:

```text
Local computer: 16,708,012,032 bytes — 66.6%
VPS:             8,384,520,192 bytes — 33.4%
Context: 2048
Devices: MTL0,RPC0
```

The automatic split limits the remote portion to leave room for RPC overhead and KV cache. A 50/50 split was tested separately and made RPC attempt to allocate approximately 16 GB on the VPS; the kernel terminated the process because of insufficient memory. This is why 50/50 is not the default for a 16 GB KVM4.

### Manual 65/35 split

This configuration was also validated:

```bash
./target/release/bymesh run qwen3-30b-a3b-q6 \
  --local-model "$BYMESH_HOME/models/qwen3-30b-a3b-q6/weights.gguf" \
  --rpc-node node-01 \
  --mode hybrid \
  --local-percent 65
```

The CLI confirmed:

```text
Weight split: local computer 65.0% | VPS(s) 35.0%
```

## Generation results

Prompt used in the benchmarks:

```text
/no_think Write a detailed explanation of hybrid computing with at least 200 words.
```

Parameters: `temperature=0`, `max_tokens=128`, local ByMesh endpoint at `127.0.0.1:11435`.

### Automatic 66.6/33.4 split

| Run | Generation | Total time | Completion | Prompt |
|---|---:|---:|---:|---:|
| 1 | 11.21 tok/s | 15,393 ms | 128 | 36 |
| 2 | 13.92 tok/s | 9,391 ms | 128 | 36 |
| 3 | 14.47 tok/s | 9,576 ms | 128 | 36 |
| Median | 13.92 tok/s | — | — | — |

The first warm request is slower because of cache and allocation effects. `tok/s` is the generation speed reported in `timings.predicted_per_second`; total time includes prompt processing and HTTP transport.

### Manual 65/35 split

| Run | Generation | Total time | Completion | Prompt |
|---|---:|---:|---:|---:|
| 1 | 10.61 tok/s | 15,345 ms | 128 | 36 |

This result is consistent with the automatic split within the variation caused by network and cache state.

### Direct confirmation generation

With `MTL0,RPC0`, 65/35, context 2048, and 64 tokens:

```text
predicted_per_second: 9.72 tok/s
prompt_per_second: 10.36 tok/s
```

During generation, RPC showed active CPU use and approximately 7.3 GB RSS.

### Speculative draft experiment

The same target, 65/35 split, context 2048, prompt, and 128-token limit were tested with a Qwen3 0.6B Q4_K_M draft extracted from Ollama. Because this `llama.cpp` build requires at least `draft_tokens + 1` output slots, the integration uses `--parallel 4 --spec-draft-n-max 3` for `K=3`.

| Configuration | Generation | Total time | Draft proposed | Draft accepted | Acceptance |
|---|---:|---:|---:|---:|---:|
| No draft, ByMesh benchmark | 11.14 tok/s | 21,056 ms | — | — | — |
| Qwen3 0.6B draft, K=3, direct engine | 1.07 tok/s | 123,677 ms | 169 | 69 | 40.8% |
| Qwen3 0.6B draft, K=3, ByMesh benchmark | 1.03 tok/s | 129,045 ms | — | — | — |
| Qwen3 0.6B draft, K=8 | 0.98 tok/s | 135,231 ms | 373 | 78 | 20.9% |

The draft was technically active and produced `draft_n`/`draft_n_accepted` metrics in the direct engine run; the complete ByMesh wrapper reproduced the result at 1.03 tok/s. It reduced throughput on this CPU/RPC topology. The extra target verification work, additional output slots, and WAN synchronization outweighed the accepted-token batching benefit. The LFM2.5-Thinking 1.2B GGUF was also inspected, but `llama.cpp` rejected it for this Qwen3 speculative path with a missing `token_embd_norm.weight` tensor; it is not a compatible draft for this target in the tested engine.

## Diagnosis that prevented a wrong conclusion

An initial attempt used `--n-gpu-layers 0` to avoid Metal OOM. That also disabled RPC offload; the VPS stayed near 1.5–1.6 GB of RAM and RPC used only a few MB. That result was local execution, not hybrid execution.

The flow was corrected to:

```text
--device MTL0,RPC0
--tensor-split local,remote
--ctx-size 2048
--n-gpu-layers all
```

After the correction, remote memory use rose to approximately 7.8 GB RSS, the service stayed active, and generation used both devices.

## Conclusions

1. The Q6 30B model fits only by using memory from both sides in this configuration.
2. The VPS genuinely participates when `RPC0` appears after the local device in `--device`.
3. The KVM4 should use a conservative remote portion; RPC overhead is larger than the raw split bytes.
4. Current performance is approximately 11–14 tok/s in warm execution.
5. The tested Qwen3 draft did not improve throughput; the complete ByMesh run produced 1.03 tok/s versus 11.14 tok/s without draft.
6. 40 tok/s is not sustainable with 4 vCPU, CPU RPC, and 87.4 ms RTT p95.
7. The most likely improvements are more VPS vCPUs, lower RTT/p95, a local or remote GPU, and fewer per-token synchronizations.

## Reproduction

```bash
export BYMESH_HOME="$PWD/.bymesh-hostinger-test"

./target/release/bymesh node benchmark node-01

./target/release/bymesh run qwen3-30b-a3b-q6 \
  --local-model "$BYMESH_HOME/models/qwen3-30b-a3b-q6/weights.gguf" \
  --rpc-node node-01 \
  --mode hybrid \
  --local-percent 65 \
  --bind 127.0.0.1:11435

./target/release/bymesh benchmark \
  --model-id qwen3-30b-a3b-q6 \
  --endpoint http://127.0.0.1:11435 \
  --engine llama.cpp-hybrid \
  --prompt '/no_think Write a detailed explanation of hybrid computing with at least 200 words.' \
  --max-tokens 128
```

During execution:

```bash
ssh user@vps 'free -h'
ssh user@vps 'ps -eo pid,%cpu,%mem,rss,cmd | grep [g]gml-rpc-server'
curl http://127.0.0.1:11435/health
```

## Verdict

Hybrid mode is functional and reproducible. The recommended configuration for the measured hardware is `--local-percent 65`, context 2048, and an SSH tunnel. Tokens per second should be treated as a performance range rather than a fixed guarantee: network conditions and cache state change each run.
