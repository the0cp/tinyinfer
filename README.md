# tinyinfer

A lightweight C++20 CPU inference runtime for graph and generative workloads.

## Capabilities

| Area | Implemented |
|---|---|
| Tensor | Shared CPU buffers, typed storage, strided views, zero-copy reshape, FP32 activations and BF16 weights |
| CPU ops | Embedding, Linear, MatMul, Add, ReLU, Softmax, RMSNorm and SwiGLU |
| Graph runtime | Graph validation, optimization, execution plans, kernel selection and sequential/parallel execution |
| Memory and profiling | Activation reuse, per-run arenas, Qwen memory planning, allocation metrics and Chrome trace export |
| LLM | Qwen2.5 decoder, GQA/MQA, RoPE, Prefill, cached Decode and greedy generation |
| KV cache | FP32 or BF16 contiguous cache, paged cache and full-block prefix sharing |
| Tokenizer | Hugging Face `tokenizer.json` through [`mlc-ai/tokenizers-cpp`](https://github.com/mlc-ai/tokenizers-cpp) submodule|

Graph and generative inference share Tensor, Buffer, CPU operators and the threading foundation.

```text
Graph -> ExecutionPlan -> selected kernels -> Tensor

Text -> Tokenizer -> Qwen2Decoder -> Prefill/Decode -> token IDs -> Text
```

## Source tree

```text
include/tinyinfer/
  core/       Tensor, Buffer, DataType, ThreadPool
  compute/    CPU operators
  graph/      static graph representation
  runtime/    execution, memory planning, kernels, profiling
  llm/        Attention, KV caches, Decoder Block, Qwen2

src/          implementations grouped by the same subsystems
apps/         user-facing CLI
examples/     small graph and operator examples
tools/        model conversion and reference checkers
tests/        unit tests
benchmark/    focused benchmarks and recorded results
```

## Build

Fedora is the reference development and benchmark environment.

The full text-generation build needs CMake 3.19+, a C++20 compiler, Git, and a Rust toolchain with Cargo.

```bash
sudo dnf install -y gcc-c++ cmake ninja-build git curl pkgconf-pkg-config
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
curl -LsSf https://astral.sh/uv/install.sh | sh
source "$HOME/.cargo/env"

git clone --recurse-submodules https://github.com/the0cp/tinyinfer.git
cd tinyinfer
cmake -S . -B build-release -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-release --parallel
ctest --test-dir build-release --output-on-failure
```

Debug builds enable AddressSanitizer and UndefinedBehaviorSanitizer for tinyinfer targets:

```bash
cmake -S . -B build-debug -G Ninja -DCMAKE_BUILD_TYPE=Debug
cmake --build build-debug --parallel
ctest --test-dir build-debug --output-on-failure
```

ThreadSanitizer uses a separate build:

```bash
sudo dnf install -y libtsan
cmake -S . -B build-tsan -G Ninja -DCMAKE_BUILD_TYPE=ThreadSanitizer
cmake --build build-tsan --parallel
ctest --test-dir build-tsan --output-on-failure
```

## Prepare models

Prepares Qwen2.5-0.5B-Instruct, Fashion-MNIST and the evaluation fixtures under `models/`:

```bash
./tools/prepare_models.sh
```

## Generate text

Generation needs `model.tiq`, `weights.bin` and `tokenizer.json`. Model evaluation also needs `model_case.bin` and `fixtures.json` from the fixture export above.

```bash
./build-release/tinyinfer generate \
  models/qwen2.5-0.5b \
  "Explain KV cache in one sentence."
```

`max-new-tokens` is optional, defaults to 1024, and must be positive. Generation stops earlier at EOS. The command reports token counts, Prefill latency, Decode latency and throughput.

## Plan Qwen memory

`inspect`, `fit` and `generate` default to BF16 KV. Use `--kv fp32` for full-precision caching. Attention accumulates in FP32 in both modes.

`inspect` reads the manifest and weight file size without loading weights. Give it the reserved capacity and optionally the actual input length including the chat template.

```bash
./build-release/tinyinfer inspect models/qwen2.5-0.5b 1024 --prompt-tokens 1004
./build-release/tinyinfer fit models/qwen2.5-0.5b 1024
```

With 1,024 BF16 slots, Qwen2.5-0.5B needs 954.29 MiB for weights and KV. Increasing the input from 28 to 1,004 tokens raises the planned CpuBuffer peak from **955.71 to 970.39 MiB**. The plan includes the larger of Prefill and Decode temporary storage.

`fit` and `--persistent-mib` cover weights and KV only. A 1,024 MiB persistent budget fits 6,972 BF16 or 3,486 FP32 slots. Use `--peak-mib` to check the full request's planned CpuBuffer peak before loading weights.

```bash
./build-release/tinyinfer generate models/qwen2.5-0.5b "Explain KV cache in one short sentence." 997 --peak-mib 956
```

This reserves 28 + 997 − 1 = 1,024 slots. The last generated token is never fed back. A 955 MiB peak budget rejects this request. Compare `planned_peak_cpu_buffer_bytes` with `peak_cpu_buffer_bytes` after generation. Leave additional room for the tokenizer, libraries, thread stacks and allocator overhead when sizing process RSS.

## Run a graph

The input file contains contiguous little-endian FP32 values matching the model input shape.

```bash
./build-release/tinyinfer run \
  models/fashion-mnist-final/model.ti \
  models/fashion-mnist-final/sample.f32
```

The command prints the output tensor, its `argmax`, runtime latency and peak managed activation bytes.

## Graph examples

```bash
./build-release/graph_demo
./build-release/graph_model_demo
./build-release/runtime_demo
```


## Benchmarks

```bash
for name in matmul graph_scheduler session profiler tensor_storage memory_plan kernel_selection kv_cache paged_kv_cache; do
  ./build-release/bench_"$name"
done
```

Measurement definitions and recorded results are in
[benchmark/RESULT.md](benchmark/RESULT.md).

## Model evaluation

The evaluation runner checks model quality, numerical agreement, runtime performance and Qwen memory scaling. It evaluates the exported Fashion-MNIST model on all 10,000 test images, compares every Qwen decoder layer and final logits against the reference through EOS, repeats CLI generation while recording Prefill/Decode and memory metrics, and runs the focused cache, Linear and memory-plan benchmarks.

```bash
build/model-env/bin/python tools/evaluate.py
```

[benchmark/evaluation](benchmark/evaluation/README.md).

![Fashion-MNIST confusion matrix](benchmark/evaluation/figures/fashion_confusion_matrix.svg)

![Qwen reference logit error](benchmark/evaluation/figures/qwen_logit_error.svg)

![Qwen per-layer mean error](benchmark/evaluation/figures/qwen_layer_mean_error.svg)

The [original capacity sweep](benchmark/evaluation/figures/qwen_memory_scaling.svg) used FP32 KV. Run `build/model-env/bin/python tools/evaluate.py --prefill-memory` to vary the input at fixed BF16 capacity.

Processing the MLP in 64-row tiles and reusing activation buffers cut Prefill workspace from [80.89 MiB](benchmark/evaluation/qwen_prefill_baseline.csv) to **16.10 MiB** at 1,004 input tokens. All [six measured CpuBuffer peaks](benchmark/evaluation/qwen_prefill.csv) matched the plan byte for byte.

![Qwen Prefill and request peak memory](benchmark/evaluation/figures/qwen_prefill.svg)

Run `build/model-env/bin/python tools/evaluate.py --compare-kv` for a separate [allocation and Decode comparison](benchmark/evaluation/qwen_kv_precision.csv) and [per-layer errors](benchmark/evaluation/qwen_kv_layers.csv). Peak RSS measurement requires GNU `time`.

At 32,768 reserved slots, KV storage fell from 768 to 384 MiB. Both modes matched all 24 greedy predictions on one reference sequence, although BF16 increased mean absolute Decode logit error from 0.0000233 to 0.0137. The capacity sweep measures allocation with a short prompt. Long-context throughput requires a separate test.

![Qwen KV storage and per-layer Decode error](benchmark/evaluation/figures/qwen_kv_precision.svg)

![KV cache speedup](benchmark/evaluation/figures/kv_cache_speedup.svg)
