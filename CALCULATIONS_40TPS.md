# Reaching 40 tokens/s in PC + VPS mode

This document treats 40 tokens/s as a measurable target, not a promise. The calculation considers an MoE similar to Qwen3-30B-A3B: approximately 30B total parameters and about 3B active parameters per token.

## 1. Memory

For Q4_K_M, the initial approximation is:

```text
raw weights = 30e9 × 4.5 / 8
            ≈ 16.9 GB

real weights with mixed Q5/Q6 blocks, metadata, and alignment
            ≈ 18–20 GB
```

With 16 GB on the PC and 24 GB on the VPS, the model can fit when split. Memory is not combined into one RAM pool: each stage needs its own weights, buffers, and part of the KV cache.

A conservative FP16 KV approximation is:

```text
KV ≈ 2 × layers × context × kv_heads × head_dim × 2 bytes
```

Start with context 4096 and increase it only after measuring free memory in each stage.

## 2. Token-by-token decoding

For two contiguous partitions, approximate time is:

```text
Ttoken = Wpc/Bpc + Wvps/Bvps + RTT + S/Bnetwork + Toverhead
TPS    = 1 / Ttoken
```

Where:

```text
Wpc + Wvps = active bytes read per token
Bpc        = effective i5 bandwidth for quantized GEMV
Bvps       = effective VPS bandwidth, not theoretical RAM bandwidth
S          = activation sent at the stage boundary
```

For 3B active parameters in Q4, weight work is roughly 1.7–2.2 GB per token after shared weights and mixed formats are considered. With a 45/55 split and plausible values:

```text
Wpc  = 0.9 GB       Bpc  = 25 GB/s
Wvps = 1.1 GB       Bvps = 20 GB/s
Toverhead = 20–40 ms

Tcompute ≈ 0.9/25 + 1.1/20 + 0.020–0.040
         ≈ 96–116 ms
```

Estimated result for one conversation:

| Network | RTT used | Estimated TPOT | Speed |
|---|---:|---:|---:|
| PC and VPS in the same region | 10–30 ms | 106–146 ms | **6.8–9.4 tok/s** |
| PC in Brazil and VPS in the EU | 180–250 ms | 276–366 ms | **2.7–3.6 tok/s** |
| Poor network or CPU-starved VPS | 250+ ms | 366+ ms | **below 2.7 tok/s** |

A 600 Mbit/s link is approximately 75 MB/s. A 16–64 KB activation takes less than 1 ms to cross that link; RTT and GEMV dominate.

## 3. Why 40 tok/s does not come from synchronous decoding

40 tok/s requires:

```text
TPOT ≤ 1000 / 40
TPOT ≤ 25 ms
```

If the PC is in Brazil and the VPS is in the EU, a single 180 ms RTT already exceeds this budget by more than seven times. No Rust optimization, activation compression, or larger port can produce 40 token-by-token iterations over that link.

Even with 15 ms RTT, approximately 10 ms would remain to process 1.7–2.2 GB of active weights. That requires roughly 170–220 GB/s of effective combined reads, plus efficient kernels, which is incompatible with an ordinary i5 and VPS.

## 4. Mathematical route toward 40

Communication must be amortized with speculative decoding:

```text
TPSspec = α × K / (RTT + Tverify(K) + Tdraft(K) + Tcontrol)
```

`K` is the number of tokens proposed by the draft model and `α` is the average acceptance rate. With batched verification and overlapped `Tdraft`, an aggressive Brazil-to-EU design scenario is:

```text
RTT              = 200 ms
K                = 20 tokens
α                = 0.85
Tverify(K)       = 180 ms
Tdraft hidden    = 0–30 ms
Tcontrol         = 0–20 ms

TPSspec ≈ 0.85 × 20 / 0.40
        ≈ 42.5 accepted tokens/s
```

This is a design limit, not a forecast. It requires all of the following:

1. a local draft model producing at least 20 candidates without blocking the VPS;
2. verification of all 20 tokens in one frame/batch;
3. a persistent KV cache at every stage;
4. only one PC↔VPS boundary in the main path;
5. MoE experts grouped by stage, without remote calls per expert;
6. Q4_K SIMD/AVX2 or AVX-512 kernels, not scalar FP32 GEMV;
7. average acceptance α near 0.85;
8. continuous p95 RTT measurement and automatic reduction of `K` when α drops.

If the draft takes 400 ms to produce 20 tokens, the calculation no longer closes:

```text
TPSspec = 17 / (0.20 + 0.18 + 0.40)
        ≈ 21.8 tok/s
```

Therefore, 40 tok/s is possible only as accepted-token speed in well-overlapped speculative blocks. It does not represent 40 complete target-model iterations per second.

## 5. ByMesh target architecture

```text
PC
 ├─ tokenizer and scheduler
 ├─ small draft model
 ├─ hot experts, when memory allows
 └─ first layer range
          │ one BYMF frame per speculative block
          ▼
VPS
 ├─ remaining layer range
 ├─ main MoE experts
 ├─ persistent remote KV cache
 └─ target-model batch verifier
```

Synchronous execution remains available for simple workloads and low-latency networks. The 40-token target should use a separate mode, internally called `batched speculative pipeline`, with dedicated metrics:

```text
proposed_tokens
accepted_tokens
alpha
verification_time
draft_time
RTT_p95
accepted_tokens_per_second
```

## Conclusion

With an i5 + 16 GB PC and an 8-vCPU + 24 GB VPS, a realistic native Transformer MoE result in synchronous decoding is approximately **3 tok/s when the PC is far from the EU** and **7–10 tok/s in the same region**.

The mathematical route to 40 exists, but it requires speculative decoding with blocks of approximately 20 tokens, high acceptance, and batched verification. The next engineering milestone is to measure this formula with a real draft model and connect the BYMF executor to `ExecutionPlan`; without that measurement, 40 remains an experimental SLO.

Technical references: [Qwen3](https://qwenlm.github.io/blog/qwen3/), [Q4_K encoding in ggml](https://github.com/ggml-org/ggml/wiki/Tensor-Encoding-Schemes), and [llama.cpp distributed RPC](https://github.com/ggml-org/llama.cpp/blob/master/tools/rpc/README.md).
