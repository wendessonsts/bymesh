# ByMesh technical references

Record of sources consulted during ByMesh architecture, implementation, and validation. Queries were performed through 2026-07-13.

## Primary sources and specifications

### llama.cpp RPC

- [Official llama.cpp RPC backend](https://github.com/ggml-org/llama.cpp/blob/master/tools/rpc/README.md)
  - `ggml-rpc-server` exposes remote devices.
  - `llama-server` accepts multiple endpoints with `--rpc`.
  - weights and KV cache can be distributed across local and remote devices.
  - a local cache reduces transfers during loading.
  - RDMA is supported in RoCEv2 environments.
  - the documentation classifies RPC as proof of concept, fragile, and unsafe for open networks.

- [Official llama-server documentation](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)
  - OpenAI-compatible API.
  - HTTP/SSE streaming.
  - options for splitting execution across devices.

### GGUF and GGML

- [Official GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)
  - header, metadata, alignment, and offsets relative to the tensor area.
  - GGML type enumeration.
  - official formula for calculating tensor size from `type_size`, `block_size`, and dimensions.

- [ggml source code](https://github.com/ggml-org/ggml)
  - reference for quantization structures and block sizes.

- [Official GGML quantization implementation](https://github.com/ggml-org/ggml/blob/master/src/ggml-quants.c)
  - reference for Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/Q8_K, IQ4_NL/IQ4_XS, TQ1_0/TQ2_0, and MXFP4 unpacking order.

- [Official quantization structures and tables](https://github.com/ggml-org/ggml/blob/master/src/ggml-common.h)
  - reference for block sizes, IQ4_NL/MXFP4 tables, and E8M0 conversion.

- [llama-cpp-2 on docs.rs](https://docs.rs/llama-cpp-2)
  - evaluation of the Rust bindings alternative.
  - the bindings track upstream quickly and require a C/C++ llama.cpp build.

### Draft model

- [LFM2.5-Thinking 1.2B on Ollama](https://ollama.com/library/lfm2.5-thinking:1.2b)
  - hybrid model for local execution, 1.17B parameters, Q4_K_M quantization, and approximately 731 MB in the Ollama distribution;
  - used by the optional draft provider through the local Ollama API; the target model still verifies the tokens.

## Related public projects

- [Petals](https://github.com/bigscience-workshop/petals)
  - block/layer inference across a network of machines.
  - persistent sessions and large-model execution over the Internet.
  - privacy warning: data may pass through other participants.

- [Petals: Collaborative Inference and Fine-tuning of Large Models](https://aclanthology.org/2023.acl-demo.54.pdf)
  - system demonstration paper.

- [Distributed inference and fine-tuning of large language models over the Internet](https://arxiv.org/abs/2312.08361)
  - analysis of distributed inference over heterogeneous latency and bandwidth links.

- [Exo](https://github.com/exo-explore/exo)
  - consumer-device clusters.
  - reference for topology discovery, grouping, and heterogeneous hardware.

- [HeteGen: Heterogeneous Parallel Inference for Large Language Models](https://proceedings.mlsys.org/paper_files/paper/2024/file/5431dca75a8d2abc1fb51e89e8324f10-Paper-Conference.pdf)
  - reference for parallel inference on devices with different capabilities.

## Papers on latency, pipelines, and optimization

- [Characterizing Communication Patterns in Distributed Large Language Model Inference](https://arxiv.org/html/2507.14392v1)
  - compares tensor parallelism, pipeline parallelism, and hybrid strategies.
  - reinforces that tensor parallelism requires high-bandwidth links, while pipeline parallelism exchanges activations point to point.

- [HPipe: Large Language Model Pipeline Parallelism for Long Context on Commodity Devices](https://aclanthology.org/2024.naacl-industry.1.pdf)
  - uses stage balancing and dynamic programming for heterogeneous devices.
  - motivated the partitioner in `crates/bymesh-edge/src/partition.rs`.

- [FlowSpec: Continuous Pipelined Speculative Decoding for Efficient Distributed LLM Inference](https://arxiv.org/html/2507.02620v1)
  - continuous pipeline and speculative decoding to reduce sparse-request effects.
  - reports gains over naive pipelines in distributed scenarios.

- [Speculative Decoding in Decentralized LLM Inference: Turning Communication Latency into Computation Throughput](https://arxiv.org/html/2511.11733)
  - formal model: `T_std = k(t0 + (N-1)t1)` vs `T_DSD = k*t0 + (N-1)t1`; speculation reduces synchronization rounds from `k` to 1.
  - measured speedups of 2.56–2.59× with Qwen3-8B and 3.5–4 accepted tokens per round.
  - reported optimum: 3–8 nodes with `3*t0 < t1 < 10*t0`, the typical WAN regime.
  - motivated `E(α, K)` and `K*` in `crates/bymesh-edge/src/spec_plan.rs`.

- [Privacy-Aware Split Inference with Speculative Decoding over Wide-Area Networks](https://arxiv.org/html/2602.16760)
  - sequential WAN decoding saturates at 8–11 tok/s with 80–100 ms RTT.
  - validated model with less than 6.2% error: `tok/s = accepted / (RTT + fixed_overhead)`.
  - confirms that exact verification produces token-identical output to the target model.

- [DiP-SD: Distributed Pipelined Speculative Decoding for LLM Inference at the Edge](https://arxiv.org/html/2604.20919v1)
  - device-distributed drafting and draft–verify pipelining by phase.

- [Real llama.cpp RPC benchmarks](https://github.com/kjaiswal/llama-cpp-distributed-benchmarks)
  - RPC over 2.5 GbE: approximately 6 tok/s; the network dominates; “RPC is for capacity, not speed”.
  - supports keeping hot weights in place and moving only activations/tokens.

- [Efficient LLM Inference over Heterogeneous Edge Networks with Speculative Decoding](https://arxiv.org/html/2510.11331v1)
  - jointly models communication, inference, batching, and speculation length.
  - uses dynamic programming for batching and speculation control.

- [Distributed Large Language Model Inference: A ML Engineer’s Guide](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2024/Archive/EECS-2024-108.pdf)
  - complementary reference for dynamic partitioning and distributed inference costs.

## Supporting references

- [Distributed llama.cpp on Jetson using RPC](https://wiki.seeedstudio.com/ai_robotics_distributed_llama_cpp_rpc_jetson/)
  - practical build and execution guide for RPC on edge devices.

- [llama.cpp RPC security analysis](https://morgannriu.fr/en/blog/llama-cpp-rpc-inference-distribuee-poc-securite)
  - supporting reference for the warning that RPC must not be exposed directly.

## Derived decisions

1. ByMesh uses pipeline/layer splitting for WAN links and reserves tensor parallelism for high-speed links.
2. Planning distinguishes `interactive_TPOT` from `pipeline_TPS`.
3. The 40 tokens/s target is equivalent to `TPOT <= 25 ms`.
4. Planning should use measured p95 RTT, not only a mean sample.
5. The native ByMesh executor must validate numerical equivalence against the reference engine before replacing the RPC adapter.
6. External RPC must operate through an SSH tunnel, private network, or authenticated transport until a native identity and authorization layer exists.
7. Per-layer cost separates `store_bytes` (capacity, including KV) from `read_bytes` (active parameters), which makes 100B+ MoE models viable across 16 GB nodes.
8. Interactive 40 tok/s depends on four measurable conditions: MoE with ≤ ~2 GB read/token, p95 RTT ≤ 3 ms between nodes (same datacenter), memory bandwidth ≥ 20–25 GB/s per node, and draft α ≥ 0.8; without them, 40 tok/s is only realistic in pipeline mode with microbatches.
