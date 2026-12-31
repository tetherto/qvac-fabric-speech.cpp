# parakeet engine: TinyASR (Zipformer2 & Zapformer)

Part of the [parakeet engine documentation](../README.md).

Clean-room Apache-2.0 C++17 `ggml` runtime for the Apache-2.0
[`TelegramMessenger/TinyASR`](https://huggingface.co/TelegramMessenger/TinyASR)
checkpoints (all 38 language packs covering 75 languages plus script variants).
Ships inside `qvac-parakeet` alongside its own `parakeet::tinyasr` C++ API,
memory-fit preflight (`include/parakeet/tinyasr_fit.h`), and `tinyasr` CLI.

## Architectures supported

| Architecture | Stacks | Decoder / Joiner | Packs |
|---|---|---|---|
| **Zipformer2** (`zipformer`) | 6 stacks (`ds = [1,2,4,8,4,2]`, `d = [192,256,384,512,384,256]`) | Stateless Conv1D + optional LSTM + optional `lang_embed`/`lang_dec`; RNN-T or TDT | 12 packs (`en-es-it-pt`, `en-ru-uk`, `fr-de`, `pl-cs-sk`, `zh`, `ar`, `hi-mr-ur`, `id-ms`, `tr-az`, `uz`, `en-fa`, `en-km`) |
| **Zapformer / Zipformer 3** (`zapformer`) | 4 stacks (`ds = [1,2,4,2]`, `d = [256,384,512,384]`, optional conv-less stack) | Stateless Conv1D + gated Conv2 + `lang_embed`/`lang_dec`; TDT (`durations = [0,1,2,3,4]`) | 26 packs (`ja`, `ko`, `vi`, `nl-sv-no-da-is-af`, `el`, `he`, `hu-fi-et`, `ro-sq`, `bg-sr-hr-bs-sl-mk`, `yue`, `th-lo`, and 15 more) |

Both offline full-context encoding and causal chunked streaming
(`Stream::accept_waveform()` + `finalize()`) are implemented natively on `ggml`
with shared CPU, GPU (`metal`, `cuda`, `vulkan`, `opencl`, `hexagon`), and
**Apple Neural Engine (Core ML)** (`coreml` / `ane` / `npu`) backend selection
via `--backend` / `Options::backend`.

## Apple Neural Engine (Core ML)

When built on Apple platforms with `-DPARAKEET_COREML=ON`, TinyASR includes a
zero-dependency C++17 Core ML MLProgram (CoreML6 / specVersion 7) + MILBlob v2
on-device compiler (`src/tinyasr/tinyasr_coreml_mil.{h,cpp}`,
`src/tinyasr/tinyasr_coreml.{h,mm}`):

- Supports both Zipformer2 and Zapformer topologies with zero pre-exported
  `.mlmodelc` downloads and zero Python/`coremltools` dependencies (numerically
  validated on Apple M4 Max with `en-es-it-pt` Zipformer2 and `ja` Zapformer).
- Emits an ANE-native 4D channel-first `[1, C, 1, T]` FP16 streaming chunk
  graph with tiled `K <= 15` depthwise convolutions, pre-projected relative
  positional encodings, overflow-proof scaled FP16 RMS/BiasNorm/SequenceNorm
  and Swoosh/Swash activations, and drift-free host FP64 master statistics for
  long-running Zapformer streams.
- Compiles once on-device via `+[MLModel compileModelAtURL:completionHandler:]`
  under a per-key `flock`, publishes atomically with `fsync` + first-writer-wins
  rename, and caches `<stem>.ane-v2-<sha256>-<osbuild>.mlmodelc` on disk
  (~0.45 s MIL compile, ~6 s first ANE compile, **57–80 ms** warm loads
  thereafter). Cache keys hash full GGUF content with SHA-256.
- Scheduled through the shared `parakeet_coreml` runtime (`engines/coreml`):
  single-admission prepare/load lanes, process-wide shared `MLModel` instances,
  corrupt-bundle quarantine + regeneration, retirement on prediction failure,
  and coordinated process-exit wait via `parakeet::coreml_arm_exit_guard()` /
  `parakeet::coreml_shutdown_for_exit()`.
- Honors `PARAKEET_COREML_DISABLE`, `PARAKEET_COREML_STRICT`,
  `PARAKEET_COREML_COMPUTE_UNITS` (default `cpu_and_ane`), and
  `QVAC_COREML_CACHE_DIR` (when `Options::coreml_cache_dir` is empty).
- Supports synchronous warm loading and optional background cold compilation
  (`Options::coreml_sync = false`, `Engine::wait_coreml()`). `Engine::transcribe()`
  honors `TranscribeRequest::streaming_chunks` explicitly: `false` always runs
  offline full-context GGML, while `true` uses causal streaming (Core ML ANE
  when ready, GGML otherwise).

## Convert

`scripts/convert-tinyasr-to-gguf.py` accepts either a Hugging Face float32
checkpoint directory (`config.json` + `tokens.json` + `model.safetensors` /
`model.dequantized.safetensors`) or a shipped `.tzf` / `.tzf.gz` file directly:

```sh
python engines/parakeet/scripts/convert-tinyasr-to-gguf.py \
    /path/to/en-es-it-pt.tzf.gz --outtype q8_0 --outfile tinyasr-en-es-it-pt.q8_0.gguf

python engines/parakeet/scripts/convert-tinyasr-to-gguf.py \
    /path/to/checkpoints/float32/ja --outtype q4_0 --outfile tinyasr-ja.q4_0.gguf
```

`--outtype` selects `f32`, `f16`, `q8_0` (recommended default), or `q4_0`.
With `q4_0`, encoder block linear matrices use `Q4_0` while embeddings,
subsampling output, and joiner matrices stay at `Q8_0`/`F16`. Convolutions,
norms, biases, stack orthogonal projections, and positional tables stay `F32`.

| Pack | Arch | `f32` | `q8_0` | `q4_0` |
|---|---|---:|---:|---:|
| `en-es-it-pt` (4 langs) | Zipformer2 RNN-T | 235.4 MiB | 67.9 MiB | 41.8 MiB |
| `ja` (3 scripts) | Zapformer TDT | 253.8 MiB | 73.3 MiB | 45.0 MiB |

## Run

```sh
# Offline transcription (greedy or modified beam search)
build-parakeet/tinyasr --model tinyasr-en-es-it-pt.q8_0.gguf --audio jfk.wav --lang en --threads 4
build-parakeet/tinyasr --model tinyasr-en-es-it-pt.q8_0.gguf --audio italian.wav --lang it --beam 4

# Causal chunked streaming
build-parakeet/tinyasr --model tinyasr-ja.q8_0.gguf --audio speech-ja.wav --lang ja --stream

# Explicit GPU or Apple Neural Engine (Core ML) backend
build-parakeet/tinyasr --model tinyasr-ja.q8_0.gguf --audio speech-ja.wav --lang ja --backend metal
build-parakeet/tinyasr --model tinyasr-en-es-it-pt.q8_0.gguf --audio jfk.wav --lang en --backend coreml --coreml-sync --stream
```

## C++ API & memory fit

Headers: [`include/parakeet/tinyasr.h`](../include/parakeet/tinyasr.h) and
[`include/parakeet/tinyasr_fit.h`](../include/parakeet/tinyasr_fit.h)
(`namespace parakeet::tinyasr`).

- `Engine(const Options &)` loads a `general.architecture = "tinyasr"` GGUF onto
  the selected backend (`cpu`, `metal`, `cuda`, `vulkan`, `opencl`, `hexagon`, or `auto`).
- `Engine::transcribe(pcm, samples, sample_rate, request)` runs 16 kHz mono float32
  inference (offline full-context by default, or causal chunked when
  `request.streaming_chunks = true`) with greedy (`beam_size = 1`) or modified beam
  search, optional context-biasing `hotwords`, and per-token / mean log-probabilities.
- `Engine::create_stream(request)` returns an incremental `Stream` supporting
  `accept_waveform()`, `partial()`, `finalize()`, and `reset()` with persistent
  scheduler reuse across chunks.
- `fit_params(options, request, audio_seconds, margin_bytes)` projects backend
  weight storage, encoder compute graph, streaming caches, host decoder/joiner
  storage, Fbank buffers, and CPU scratch from GGUF metadata alone without reading
  weights, returning `parakeet::FitResult`. When a Core ML backend is active
  (and `PARAKEET_COREML_DISABLE` is unset), it returns `FitStatus::Error` with
  `reason = "coreml-memory-estimate-unavailable"` per the shared speech fit
  contract.

## Validation & measurements (Apple M4 Max)

- **PyTorch numerical parity** (`test-tinyasr-parity`, F32 GGUF vs Apache-2.0 PyTorch):
  - Lhotse 80-bin Fbank: `cos = 1.0000000`, `rel_l2 = 1.0e-6..5.9e-6`.
  - Zipformer2 (`en-es-it-pt`, `jfk.wav`, 273×512): CPU `cos = 1.0000000` (`rel_l2 = 9.4e-7`, `max_abs = 1.6e-6`); Metal `cos = 0.9999999` (`rel_l2 = 4.3e-4`).
  - Zapformer (`ja`, 154×512): CPU `cos = 1.0000000` (`rel_l2 = 2.0e-6`, `max_abs = 3.4e-7`); Metal `cos = 0.9999993` (`rel_l2 = 1.2e-3`).
- **Streaming vs chunked-offline equivalence** (`test-tinyasr`): max diff `1.2e-7` on Zipformer2 and `< 1e-4` on Zapformer; bit-exact `0.0` Fbank batch vs stream.
- **Recorded speed (`q8_0`, 4 CPU threads / Metal):**
  - Zipformer2 `en-es-it-pt` (`jfk.wav`, 11.0 s): **65.3× RT** on CPU (120 ms encode + 44 ms decode).
  - Zapformer `ja` (6.24 s): **56.8× RT** on CPU (81 ms encode + 26 ms decode), **100.7× RT** on Metal (35 ms encode + 24 ms decode).
- **Apple Neural Engine (`test-tinyasr-coreml`, `PARAKEET_COREML=ON`, M4 Max):**
  - Zipformer2 `en-es-it-pt`: **100.0% ANE** (`MLComputePlan`: 2,599 ANE / 0 GPU / 0 CPU), **71–79 ms** warm load, **2.25–2.58 ms/chunk (137–146× RT)**, `cos = 0.99994` (min chunk `0.99991`, partial-chunk flush `0.99991`), identical EN/IT/ES transcripts.
  - Zapformer `ja`: **100.0% ANE** (`MLComputePlan`: 2,273 ANE / 0 GPU / 0 CPU), **56 ms** warm load, **2.57 ms/chunk (130× RT)**, `cos = 0.9986` (partial-chunk flush `0.9989`, 520-chunk long-stream tail `0.9978`), identical JA transcript.
- **CTest targets:**
  - `test-tinyasr` (`unit`, model-free): Fbank, synthetic Zipformer2 + LSTM & Zapformer + TDT + Conv2 offline/streaming/beam/hotwords/log-probs/hardening/CLI tests.
  - `test-tinyasr-fit` (`unit`, model-free): metadata-only weightless memory-fit parity, offline & streaming workload scaling, saturated margins, invalid inputs.
  - `test-tinyasr-<backend>` (`gpu`, model-free): CPU vs GPU offline & streaming parity.
  - `test-tinyasr-coreml` (`fixture;coreml`, Apple): on-device MIL compile, 100% ANE `MLComputePlan`, warm cache hit, streaming parity, and background ANE compile handoff.
  - `test-converter-tinyasr` (`unit`, model-free): `.tzf.gz` and HF `safetensors` conversion + Zapformer projection scale parity.
  - `test-tinyasr-parity` (`fixture`, self-skips without `TINYASR_PARITY_MODEL` / `TINYASR_PARITY_REF_DIR`, generated by `scripts/dump-tinyasr-reference.py`).
