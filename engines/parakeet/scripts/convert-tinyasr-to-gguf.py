#!/usr/bin/env python3
"""Convert a TelegramMessenger/TinyASR model (Apache-2.0) to GGUF for qvac-parakeet.

Supports both TinyASR architectures across all 38 shipped language packs:
  - zipformer (Icefall Zipformer2, 6 stacks, RNN-T or TDT, optional LSTM decoder)
  - zapformer (Icefall Zapformer / Zipformer 3, 4 stacks, TDT, optional Conv2 decoder)

Accepts either:
  1. A Hugging Face float32 checkpoint directory containing `config.json`,
     `tokens.json`, and `model.safetensors` or `model.dequantized.safetensors`, OR
  2. A shipped `.tzf` / `.tzf.gz` runtime model file directly (TZF3..TZF7).

Usage:
  convert-tinyasr-to-gguf.py <checkpoint_dir_or_tzf>
      [--outtype f32|f16|q8_0|q4_0] [--outfile out.gguf]
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import re
import struct
from pathlib import Path
from typing import Any

import gguf
import numpy as np

ARCH = "tinyasr"

OUTTYPES = {
    "f32": gguf.GGMLQuantizationType.F32,
    "f16": gguf.GGMLQuantizationType.F16,
    "q8_0": gguf.GGMLQuantizationType.Q8_0,
    "q4_0": gguf.GGMLQuantizationType.Q4_0,
}

FILE_TYPES = {
    "f32": gguf.LlamaFileType.ALL_F32,
    "f16": gguf.LlamaFileType.MOSTLY_F16,
    "q8_0": gguf.LlamaFileType.MOSTLY_Q8_0,
    "q4_0": gguf.LlamaFileType.MOSTLY_Q4_0,
}

SAFETENSORS_DTYPES = {
    "F16": np.dtype("<f2"),
    "F32": np.dtype("<f4"),
    "F64": np.dtype("<f8"),
}

# ---------------------------------------------------------------------------
# Pure-NumPy readers for TZF3..TZF7 and SafeTensors (no torch dependency)
# ---------------------------------------------------------------------------


class _TzfReader:
    def __init__(self, data: bytes):
        self.data = data
        self.pos = 0

    def take(self, n: int) -> bytes:
        if n < 0 or self.pos + n > len(self.data):
            raise ValueError("truncated TZF file")
        out = self.data[self.pos : self.pos + n]
        self.pos += n
        return out

    def number(self, fmt: str) -> int:
        return struct.unpack("<" + fmt, self.take(struct.calcsize("<" + fmt)))[0]

    def string(self) -> str:
        return self.take(self.number("H")).decode("utf-8")

    def align4(self) -> None:
        rem = (-self.pos) % 4
        if rem:
            self.take(rem)


def _unpack_tzf_codes(raw: bytes, bits: int) -> np.ndarray:
    if bits == 8:
        return np.frombuffer(raw, dtype=np.int8).astype(np.float32)
    if bits == 4:
        packed = np.frombuffer(raw, dtype=np.uint8)
        codes = np.empty(len(packed) * 2, dtype=np.float32)
        codes[0::2] = (packed & 15).astype(np.float32) - 8.0
        codes[1::2] = (packed >> 4).astype(np.float32) - 8.0
        return codes
    raise ValueError(f"unsupported TZF quantization bits: {bits}")


def load_tzf(path: Path) -> tuple[dict[str, Any], dict[str, np.ndarray], list[str], bool]:
    raw_bytes = gzip.open(path, "rb").read() if path.suffix == ".gz" else path.read_bytes()
    r = _TzfReader(raw_bytes)
    magic = r.take(4).decode("ascii")
    if magic not in ("TZF3", "TZF4", "TZF5", "TZF6", "TZF7"):
        raise ValueError(f"unsupported TZF format magic: {magic!r}")

    runtime_cfg: dict[str, int] = {}
    for _ in range(r.number("I")):
        k = r.string()
        runtime_cfg[k] = r.number("i")

    text_cfg: dict[str, str] = {}
    for _ in range(r.number("I")):
        k = r.string()
        text_cfg[k] = r.string()

    state: dict[str, np.ndarray] = {}
    for _ in range(r.number("I")):
        key = r.string()
        kind = r.number("B")
        ndim = r.number("B")
        shape = [r.number("I") for _ in range(ndim)]
        count = math.prod(shape) if shape else 1
        if key in state or (shape and not all(shape)):
            raise ValueError(f"invalid TZF tensor entry: {key!r}")
        if kind == 0:
            r.align4()
            arr = np.frombuffer(r.take(count * 4), dtype="<f4").copy().reshape(shape)
        elif kind == 1:
            bits = r.number("B")
            group = r.number("I")
            scale_type = r.number("B")
            if not shape or bits not in (4, 8) or group < 1 or scale_type not in (0, 1):
                raise ValueError(f"invalid TZF quantization metadata for {key!r}")
            rows = shape[0]
            cols = math.prod(shape[1:])
            padded = ((cols + group - 1) // group) * group
            r.align4()
            qbytes = r.take((rows * padded * bits + 7) // 8)
            r.align4()
            sbytes = r.take(rows * (padded // group) * (2 if scale_type else 4))
            scales = np.frombuffer(sbytes, dtype="<f2" if scale_type else "<f4").astype(np.float32)
            weights = _unpack_tzf_codes(qbytes, bits)[: rows * padded].reshape(-1, group) * scales[:, None]
            arr = weights.reshape(rows, padded)[:, :cols].copy().reshape(shape)
        else:
            raise ValueError(f"unknown TZF tensor storage kind {kind} for {key!r}")
        if not np.isfinite(arr).all():
            raise ValueError(f"non-finite values in tensor {key!r}")
        state[key] = arr

    tokens = [r.string() for _ in range(r.number("I"))]
    if r.pos != len(raw_bytes):
        raise ValueError(f"unexpected {len(raw_bytes) - r.pos} trailing bytes in {path}")

    arch = text_cfg.get("arch") or ("zapformer" if runtime_cfg.get("arch", 0) == 1 else "zipformer")
    config = {
        "format": magic,
        "architecture": arch,
        "runtime_config": runtime_cfg,
        "text_config": text_cfg,
    }
    # TZF exports already fold Zapformer OrthogonalLinear stack projection scales.
    return config, state, tokens, True


def load_safetensors_dir(model_dir: Path) -> tuple[dict[str, Any], dict[str, np.ndarray], list[str], bool]:
    cfg_path = model_dir / "config.json"
    if not cfg_path.exists():
        cfg_path = model_dir / "runtime_config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"missing config.json (or runtime_config.json) in {model_dir}")
    config = json.loads(cfg_path.read_text(encoding="utf-8"))

    tok_path = model_dir / "tokens.json"
    if tok_path.exists():
        tokens = json.loads(tok_path.read_text(encoding="utf-8"))
        if isinstance(tokens, dict) and "tokens" in tokens:
            tokens = tokens["tokens"]
    elif "tokens" in config:
        tokens = list(config["tokens"])
    else:
        raise FileNotFoundError(f"missing tokens.json in {model_dir}")

    st_candidates = [
        model_dir / "model.safetensors",
        model_dir / "model.dequantized.safetensors",
    ]
    st_path = next((p for p in st_candidates if p.exists()), None)
    if st_path is None:
        shards = sorted(model_dir.glob("*.safetensors"))
        if len(shards) == 1:
            st_path = shards[0]
        else:
            raise FileNotFoundError(f"cannot locate safetensors file in {model_dir}")

    state: dict[str, np.ndarray] = {}
    st_meta: dict[str, Any] = {}
    with st_path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
        data_start = 8 + header_len
        st_meta = header.get("__metadata__", {}) or {}
        for name, info in header.items():
            if name == "__metadata__":
                continue
            dtype_name = info["dtype"]
            shape = tuple(int(v) for v in info["shape"])
            off0, off1 = int(info["data_offsets"][0]), int(info["data_offsets"][1])
            f.seek(data_start + off0)
            raw = f.read(off1 - off0)
            if dtype_name == "BF16":
                u16 = np.frombuffer(raw, dtype="<u2")
                arr = (u16.astype(np.uint32) << 16).view(np.float32).reshape(shape).copy()
            elif dtype_name in SAFETENSORS_DTYPES:
                arr = np.frombuffer(raw, dtype=SAFETENSORS_DTYPES[dtype_name]).astype(np.float32).reshape(shape).copy()
            else:
                continue  # skip integer bookkeeping buffers if any
            if not np.isfinite(arr).all():
                raise ValueError(f"non-finite values in tensor {name!r}")
            state[name] = arr

    # HF checkpoints/float32/* use training layout (proj.weight NOT folded).
    # Only skip folding if explicitly tagged as runtime layout.
    layout = str(st_meta.get("layout", "training")).lower()
    proj_already_folded = layout == "runtime"
    return config, state, [str(t) for t in tokens], proj_already_folded


# ---------------------------------------------------------------------------
# Tensor mapping & GGUF writer
# ---------------------------------------------------------------------------


def _as_1d_f32(arr: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(arr, dtype=np.float32)
    return a.reshape(1) if a.ndim == 0 else a


def _stack_int_list(rcfg: dict[str, int], key: str, n_stacks: int, default: int = 0) -> list[int]:
    return [int(rcfg.get(f"{key}.{s}", default)) for s in range(n_stacks)]


def _quantizable(arr: np.ndarray, qtype: gguf.GGMLQuantizationType) -> bool:
    if qtype in (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16):
        return True
    block_size = gguf.GGML_QUANT_SIZES[qtype][0]
    return arr.ndim == 2 and arr.shape[-1] % block_size == 0


class _Emitter:
    def __init__(self, writer: gguf.GGUFWriter, outtype: str):
        self.writer = writer
        self.outtype = outtype
        self.qtype = OUTTYPES[outtype]
        self.names: set[str] = set()
        self.bytes_total = 0

    def _add(self, name: str, arr: np.ndarray, raw_dtype: gguf.GGMLQuantizationType | None = None) -> None:
        if len(name) >= 64:
            raise ValueError(f"GGUF tensor name exceeds GGML_MAX_NAME (63): {name!r}")
        if name in self.names:
            raise ValueError(f"duplicate GGUF tensor name: {name!r}")
        self.writer.add_tensor(name, arr, raw_dtype=raw_dtype)
        self.names.add(name)
        self.bytes_total += int(arr.nbytes)

    def exact(self, name: str, arr: np.ndarray) -> None:
        self._add(name, _as_1d_f32(arr))

    def linear(self, name: str, arr: np.ndarray, high_precision: bool = False) -> None:
        data = np.ascontiguousarray(arr, dtype=np.float32)
        if data.ndim != 2:
            raise ValueError(f"expected 2D matrix for {name!r}, got shape {data.shape}")
        qtype = self.qtype
        # Match TinyASR's sensitivity split: keep embeddings / subsampling out / joiner out
        # at >= Q8_0 even when --outtype q4_0 is selected.
        if high_precision and qtype == gguf.GGMLQuantizationType.Q4_0:
            qtype = gguf.GGMLQuantizationType.Q8_0
        if qtype == gguf.GGMLQuantizationType.F32:
            self._add(name, data)
        elif qtype == gguf.GGMLQuantizationType.F16 or data.shape[0] < 64 or not _quantizable(data, qtype):
            self._add(name, data.astype(np.float16))
        else:
            qdata = gguf.quants.quantize(data, qtype)
            self._add(name, qdata, raw_dtype=qtype)


def _infer_arch(config: dict[str, Any], state: dict[str, np.ndarray]) -> str:
    arch = str(config.get("architecture") or config.get("text_config", {}).get("arch") or "").lower()
    if arch in ("zipformer", "zapformer"):
        return arch
    if "encoder.encoders.0.proj.weight" in state or config.get("runtime_config", {}).get("arch", 0) == 1:
        return "zapformer"
    return "zipformer"


def _emit_subsampling(emitter: _Emitter, state: dict[str, np.ndarray], arch: str) -> None:
    conv_indices = sorted(
        {
            int(m.group(1))
            for k in state
            if (m := re.fullmatch(r"encoder_embed\.conv\.(\d+)\.weight", k)) is not None
        }
    )
    if len(conv_indices) != 3:
        raise ValueError(f"expected 3 subsampling conv2d layers, found indices {conv_indices}")

    for i, idx in enumerate(conv_indices):
        emitter.exact(f"enc_emb.conv{i}.weight", state[f"encoder_embed.conv.{idx}.weight"])
        emitter.exact(f"enc_emb.conv{i}.bias", state[f"encoder_embed.conv.{idx}.bias"])

    emitter.exact("enc_emb.cn.dw.weight", state["encoder_embed.convnext.depthwise_conv.weight"])
    emitter.exact("enc_emb.cn.dw.bias", state["encoder_embed.convnext.depthwise_conv.bias"])

    pw1 = state["encoder_embed.convnext.pointwise_conv1.weight"]
    pw2 = state["encoder_embed.convnext.pointwise_conv2.weight"]
    if pw1.ndim == 4:
        assert pw1.shape[2:] == (1, 1), pw1.shape
        pw1 = pw1.reshape(pw1.shape[0], pw1.shape[1])
    if pw2.ndim == 4:
        assert pw2.shape[2:] == (1, 1), pw2.shape
        pw2 = pw2.reshape(pw2.shape[0], pw2.shape[1])
    emitter.linear("enc_emb.cn.pw1.weight", pw1, high_precision=True)
    emitter.exact("enc_emb.cn.pw1.bias", state["encoder_embed.convnext.pointwise_conv1.bias"])
    emitter.linear("enc_emb.cn.pw2.weight", pw2, high_precision=True)
    emitter.exact("enc_emb.cn.pw2.bias", state["encoder_embed.convnext.pointwise_conv2.bias"])

    emitter.linear("enc_emb.out.weight", state["encoder_embed.out.weight"], high_precision=True)
    emitter.exact("enc_emb.out.bias", state["encoder_embed.out.bias"])

    if arch == "zipformer":
        emitter.exact("enc_emb.norm.bias", state["encoder_embed.out_norm.bias"])
        emitter.exact("enc_emb.norm.log_scale", state["encoder_embed.out_norm.log_scale"])


def _emit_zipformer_encoder(
    emitter: _Emitter,
    state: dict[str, np.ndarray],
    n_stacks: int,
    num_layers: list[int],
    ds_factors: list[int],
) -> None:
    for s in range(n_stacks):
        ds = ds_factors[s]
        if ds > 1:
            emitter.exact(f"enc.s{s}.ds.bias", state[f"encoder.encoders.{s}.downsample.bias"])
            emitter.exact(f"enc.s{s}.comb.scale", state[f"encoder.encoders.{s}.out_combiner.bypass_scale"])
            layer_prefix = f"encoder.encoders.{s}.encoder.layers"
        else:
            layer_prefix = f"encoder.encoders.{s}.layers"

        for l in range(num_layers[s]):
            sp = f"{layer_prefix}.{l}"
            dp = f"enc.s{s}.l{l}"

            emitter.linear(f"{dp}.aw.in.weight", state[f"{sp}.self_attn_weights.in_proj.weight"])
            emitter.exact(f"{dp}.aw.in.bias", state[f"{sp}.self_attn_weights.in_proj.bias"])
            emitter.exact(f"{dp}.aw.pos.weight", state[f"{sp}.self_attn_weights.linear_pos.weight"])

            for sa_idx in (1, 2):
                emitter.linear(f"{dp}.sa{sa_idx}.in.weight", state[f"{sp}.self_attn{sa_idx}.in_proj.weight"])
                emitter.exact(f"{dp}.sa{sa_idx}.in.bias", state[f"{sp}.self_attn{sa_idx}.in_proj.bias"])
                emitter.linear(f"{dp}.sa{sa_idx}.out.weight", state[f"{sp}.self_attn{sa_idx}.out_proj.weight"])
                emitter.exact(f"{dp}.sa{sa_idx}.out.bias", state[f"{sp}.self_attn{sa_idx}.out_proj.bias"])

            emitter.linear(f"{dp}.na.in.weight", state[f"{sp}.nonlin_attention.in_proj.weight"])
            emitter.exact(f"{dp}.na.in.bias", state[f"{sp}.nonlin_attention.in_proj.bias"])
            emitter.linear(f"{dp}.na.out.weight", state[f"{sp}.nonlin_attention.out_proj.weight"])
            emitter.exact(f"{dp}.na.out.bias", state[f"{sp}.nonlin_attention.out_proj.bias"])

            for ff_idx in (1, 2, 3):
                emitter.linear(f"{dp}.ff{ff_idx}.in.weight", state[f"{sp}.feed_forward{ff_idx}.in_proj.weight"])
                emitter.exact(f"{dp}.ff{ff_idx}.in.bias", state[f"{sp}.feed_forward{ff_idx}.in_proj.bias"])
                emitter.linear(f"{dp}.ff{ff_idx}.out.weight", state[f"{sp}.feed_forward{ff_idx}.out_proj.weight"])
                emitter.exact(f"{dp}.ff{ff_idx}.out.bias", state[f"{sp}.feed_forward{ff_idx}.out_proj.bias"])

            for c_idx in (1, 2):
                cp = f"{sp}.conv_module{c_idx}"
                emitter.linear(f"{dp}.c{c_idx}.in.weight", state[f"{cp}.in_proj.weight"])
                emitter.exact(f"{dp}.c{c_idx}.in.bias", state[f"{cp}.in_proj.bias"])
                emitter.exact(f"{dp}.c{c_idx}.dw_c.weight", state[f"{cp}.depthwise_conv.causal_conv.weight"])
                emitter.exact(f"{dp}.c{c_idx}.dw_c.bias", state[f"{cp}.depthwise_conv.causal_conv.bias"])
                emitter.exact(f"{dp}.c{c_idx}.dw_k.weight", state[f"{cp}.depthwise_conv.chunkwise_conv.weight"])
                emitter.exact(f"{dp}.c{c_idx}.dw_k.bias", state[f"{cp}.depthwise_conv.chunkwise_conv.bias"])
                emitter.exact(f"{dp}.c{c_idx}.dw_s", state[f"{cp}.depthwise_conv.chunkwise_conv_scale"])
                emitter.linear(f"{dp}.c{c_idx}.out.weight", state[f"{cp}.out_proj.weight"])
                emitter.exact(f"{dp}.c{c_idx}.out.bias", state[f"{cp}.out_proj.bias"])

            emitter.exact(f"{dp}.norm.bias", state[f"{sp}.norm.bias"])
            emitter.exact(f"{dp}.norm.log_scale", state[f"{sp}.norm.log_scale"])
            emitter.exact(f"{dp}.byp_mid", state[f"{sp}.bypass_mid.bypass_scale"])
            emitter.exact(f"{dp}.byp", state[f"{sp}.bypass.bypass_scale"])

    emitter.exact("enc.out_ds.bias", state["encoder.downsample_output.bias"])


def _emit_zapformer_encoder(
    emitter: _Emitter,
    state: dict[str, np.ndarray],
    n_stacks: int,
    num_layers: list[int],
    cnn_kernels: list[int],
    proj_already_folded: bool,
) -> None:
    for s in range(n_stacks):
        sb = f"encoder.encoders.{s}"
        proj_w = state[f"{sb}.proj.weight"].astype(np.float32, copy=True)
        if not proj_already_folded:
            proj_w = proj_w * np.float32((proj_w.shape[1] ** -0.5) / 0.3)
        # Keep stack orthogonal projection exact (used both forward and transposed).
        emitter.exact(f"enc.s{s}.proj.weight", proj_w)
        emitter.exact(f"enc.s{s}.res_scales", state[f"{sb}.residual_scales"])
        emitter.exact(f"enc.s{s}.in_scale", state[f"{sb}.input_scale"])

        for l in range(num_layers[s]):
            sp = f"{sb}.layers.{l}"
            dp = f"enc.s{s}.l{l}"

            emitter.linear(f"{dp}.ff1.in.weight", state[f"{sp}.feed_forward1.in_proj.weight"])
            emitter.exact(f"{dp}.ff1.in.bias", state[f"{sp}.feed_forward1.in_proj.bias"])
            emitter.linear(f"{dp}.ff1.out.weight", state[f"{sp}.feed_forward1.out_proj.weight"])
            emitter.exact(f"{dp}.ff1.out.bias", state[f"{sp}.feed_forward1.out_proj.bias"])

            emitter.exact(f"{dp}.sa.norm.scale", state[f"{sp}.self_attn.in_norm.scale"])
            emitter.exact(f"{dp}.sa.norm.eps", state[f"{sp}.self_attn.in_norm.eps"])
            emitter.linear(f"{dp}.sa.qkp.weight", state[f"{sp}.self_attn.qkp_in_proj.weight"])
            emitter.exact(f"{dp}.sa.qkp.bias", state[f"{sp}.self_attn.qkp_in_proj.bias"])
            emitter.exact(f"{dp}.sa.rpos.weight", state[f"{sp}.self_attn.rel_pos.weight"])
            emitter.linear(f"{dp}.sa.vg.weight", state[f"{sp}.self_attn.vg_in_proj.weight"])
            emitter.exact(f"{dp}.sa.vg.bias", state[f"{sp}.self_attn.vg_in_proj.bias"])
            emitter.exact(f"{dp}.sa.wm", state[f"{sp}.self_attn.weighted_mean.weights"])
            emitter.linear(f"{dp}.sa.out.weight", state[f"{sp}.self_attn.out_proj.weight"])
            emitter.exact(f"{dp}.sa.out.bias", state[f"{sp}.self_attn.out_proj.bias"])

            if cnn_kernels[s] > 0:
                emitter.linear(f"{dp}.conv.in.weight", state[f"{sp}.conv_module.in_proj.weight"])
                emitter.exact(f"{dp}.conv.in.bias", state[f"{sp}.conv_module.in_proj.bias"])
                emitter.exact(f"{dp}.conv.dw.weight", state[f"{sp}.conv_module.depthwise_conv.weight"])
                emitter.exact(f"{dp}.conv.wm", state[f"{sp}.conv_module.weighted_mean.weights"])
                emitter.linear(f"{dp}.conv.out.weight", state[f"{sp}.conv_module.out_proj.weight"])
                emitter.exact(f"{dp}.conv.out.bias", state[f"{sp}.conv_module.out_proj.bias"])

                emitter.linear(f"{dp}.ff2.in.weight", state[f"{sp}.feed_forward2.in_proj.weight"])
                emitter.exact(f"{dp}.ff2.in.bias", state[f"{sp}.feed_forward2.in_proj.bias"])
                emitter.linear(f"{dp}.ff2.out.weight", state[f"{sp}.feed_forward2.out_proj.weight"])
                emitter.exact(f"{dp}.ff2.out.bias", state[f"{sp}.feed_forward2.out_proj.bias"])

            emitter.exact(f"{dp}.norm.scale", state[f"{sp}.norm.scale"])
            emitter.exact(f"{dp}.norm.offset", state[f"{sp}.norm.offset"])
            emitter.exact(f"{dp}.norm.b_rms", state[f"{sp}.norm.ballast_rms"])
            emitter.exact(f"{dp}.norm.b_frm", state[f"{sp}.norm.ballast_frames"])

    emitter.exact("enc.out_norm.scale", state["encoder.out_norm.scale"])
    emitter.exact("enc.out_norm.eps", state["encoder.out_norm.eps"])


def _emit_decoder_and_joiner(emitter: _Emitter, state: dict[str, np.ndarray], vocab_size: int) -> dict[str, int]:
    # Embedding stays F32 or F16 (or Q8_0) — keep F32/F16 for fast direct CPU lookup without dequant overhead.
    emb = state["decoder.embedding.weight"]
    if emb.shape[0] < vocab_size:
        # Training-layout checkpoints for aliased multi-dialect packs (e.g. Arabic)
        # omit dead `<unused>` vocab blocks that tokens.json includes. Pad with zeros.
        pad = np.zeros((vocab_size - emb.shape[0], emb.shape[1]), dtype=np.float32)
        emb = np.concatenate([emb, pad], axis=0)
    if emitter.outtype == "f32":
        emitter.exact("dec.emb.weight", emb)
    else:
        emitter._add("dec.emb.weight", np.ascontiguousarray(emb, dtype=np.float16))

    if "decoder.conv.weight" in state:
        emitter.exact("dec.conv.weight", state["decoder.conv.weight"])

    dec_conv2_k = 0
    if "decoder.conv2_dw.weight" in state:
        dec_conv2_k = int(state["decoder.conv2_dw.weight"].shape[-1])
        emitter.exact("dec.c2.dw.weight", state["decoder.conv2_dw.weight"])
        emitter.exact("dec.c2.dw.bias", state["decoder.conv2_dw.bias"])
        emitter.linear("dec.c2.in.weight", state["decoder.conv2_in.weight"], high_precision=True)
        emitter.exact("dec.c2.in.bias", state["decoder.conv2_in.bias"])
        emitter.linear("dec.c2.out.weight", state["decoder.conv2_out.weight"], high_precision=True)
        emitter.exact("dec.c2.gate", state["decoder.conv2_gate.g"])

    dec_lstm_hidden = 0
    if "decoder.lstm.weight_ih_l0" in state:
        dec_lstm_hidden = int(state["decoder.lstm.weight_hh_l0"].shape[1])
        emitter.exact("dec.lstm.w_ih", state["decoder.lstm.weight_ih_l0"])
        emitter.exact("dec.lstm.w_hh", state["decoder.lstm.weight_hh_l0"])
        emitter.exact("dec.lstm.b_ih", state["decoder.lstm.bias_ih_l0"])
        emitter.exact("dec.lstm.b_hh", state["decoder.lstm.bias_hh_l0"])
        emitter.exact("dec.lstm.proj.weight", state["decoder.lstm_proj.weight"])
        emitter.exact("dec.lstm.gate", state["decoder.lstm_gate_m.g"])

    if "lang_embed.weight" in state:
        emitter.exact("lang_embed.weight", state["lang_embed.weight"])
    if "lang_dec.weight" in state:
        emitter.exact("lang_dec.weight", state["lang_dec.weight"])

    emitter.linear("join.enc.weight", state["joiner.encoder_proj.weight"], high_precision=True)
    emitter.exact("join.enc.bias", state["joiner.encoder_proj.bias"])
    emitter.linear("join.dec.weight", state["joiner.decoder_proj.weight"], high_precision=True)
    emitter.exact("join.dec.bias", state["joiner.decoder_proj.bias"])

    jout_w = state["joiner.output_linear.weight"]
    jout_b = state["joiner.output_linear.bias"]
    if jout_w.shape[0] < vocab_size:
        dead = vocab_size - jout_w.shape[0]
        jout_w = np.concatenate([jout_w, np.zeros((dead, jout_w.shape[1]), dtype=np.float32)], axis=0)
        jout_b = np.concatenate([jout_b, np.full((dead,), -1.0e4, dtype=np.float32)], axis=0)
    emitter.linear("join.out.weight", jout_w, high_precision=True)
    emitter.exact("join.out.bias", jout_b)

    num_durations = 0
    if "joiner.duration_linear.weight" in state:
        num_durations = int(state["joiner.duration_linear.weight"].shape[0])
        emitter.exact("join.dur.weight", state["joiner.duration_linear.weight"])
        emitter.exact("join.dur.bias", state["joiner.duration_linear.bias"])

    return {
        "dec_conv2_k": dec_conv2_k,
        "dec_lstm_hidden": dec_lstm_hidden,
        "num_durations": num_durations,
    }


def convert(source: Path, outfile: Path, outtype: str) -> None:
    if source.is_dir():
        config, state, tokens, proj_already_folded = load_safetensors_dir(source)
        model_name = f"tinyasr-{source.name}"
    else:
        config, state, tokens, proj_already_folded = load_tzf(source)
        stem = source.name
        for suf in (".tzf.gz", ".tzf"):
            if stem.endswith(suf):
                stem = stem[: -len(suf)]
        model_name = f"tinyasr-{stem}"

    arch = _infer_arch(config, state)
    rcfg: dict[str, int] = {k: int(v) for k, v in config.get("runtime_config", {}).items()}
    tcfg: dict[str, str] = {k: str(v) for k, v in config.get("text_config", {}).items()}

    n_stacks = int(rcfg["n_stacks"])
    num_layers = _stack_int_list(rcfg, "num_encoder_layers", n_stacks)
    ds_factors = _stack_int_list(rcfg, "downsampling_factor", n_stacks)
    enc_dims = _stack_int_list(rcfg, "encoder_dim", n_stacks)
    num_heads = _stack_int_list(rcfg, "num_heads", n_stacks)
    query_head_dims = _stack_int_list(rcfg, "query_head_dim", n_stacks)
    value_head_dims = _stack_int_list(rcfg, "value_head_dim", n_stacks)
    pos_head_dims = _stack_int_list(rcfg, "pos_head_dim", n_stacks)
    cnn_kernels = _stack_int_list(rcfg, "cnn_module_kernel", n_stacks)

    if arch == "zipformer":
        ff_dims = _stack_int_list(rcfg, "feedforward_dim", n_stacks)
        pos_dim = int(rcfg["pos_dim"])
        num_freqs = 0
        out_ds = int(rcfg.get("output_downsampling_factor", 2))
    else:
        ff_dims = [
            int(state[f"encoder.encoders.{s}.layers.0.feed_forward1.in_proj.weight"].shape[0])
            for s in range(n_stacks)
        ]
        pos_dim = 0
        num_freqs = int(state["encoder.encoders.0.layers.0.self_attn.rel_pos.weight"].shape[-1]) // 2
        out_ds = int(rcfg.get("output_downsampling_factor", 2))

    vocab_size = len(tokens)
    blank_id = int(rcfg.get("blank", 0))
    decoder_dim = int(state["decoder.embedding.weight"].shape[1])
    joiner_dim = int(state["joiner.encoder_proj.weight"].shape[0])
    encoder_out_dim = int(state["joiner.encoder_proj.weight"].shape[1])
    context_size = int(rcfg.get("context", 2))
    chunk_frames = int(rcfg.get("chunk", 16))
    left_context_frames = int(rcfg.get("left_context", 128))

    n_langs = int(rcfg.get("n_langs", 1))
    shared_vocab = int(rcfg.get("shared", vocab_size))
    lang_vocab_size = int(rcfg.get("lang_size", 0))
    # Zipformer TZF3..TZF7 exports omit first_block_all and always allow block 0
    # alongside the selected language's block (used for Latin code-switching and
    # aliased dialect packs such as Arabic). Zapformer writes first_block_all explicitly.
    default_fba = 1 if arch == "zipformer" else 0
    first_block_all = bool(rcfg.get("first_block_all", default_fba))

    langs = [tcfg.get(f"lang.{k}", f"lang{k}") for k in range(n_langs)]
    lang_own = [tcfg.get(f"lang.{k}.own", "") for k in range(n_langs)]
    lang_full_stop = [tcfg.get(f"lang.{k}.full_stop", ".") for k in range(n_langs)]
    lang_quotes = [tcfg.get(f"lang.{k}.quotes", "") for k in range(n_langs)]
    lang_units = [tcfg.get(f"lang.{k}.units", "") for k in range(n_langs)]
    lang_ends = [tcfg.get(f"lang.{k}.ends", "") for k in range(n_langs)]
    lang_trim = [tcfg.get(f"lang.{k}.trim", "") for k in range(n_langs)]

    outfile.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(str(outfile), ARCH)
    writer.add_name(model_name)
    writer.add_file_type(FILE_TYPES[outtype])
    writer.add_quantization_version(gguf.GGML_QUANT_VERSION)

    writer.add_string(f"{ARCH}.arch", arch)
    writer.add_uint32(f"{ARCH}.sample_rate", 16000)
    writer.add_uint32(f"{ARCH}.n_mels", 80)
    writer.add_uint32(f"{ARCH}.n_stacks", n_stacks)
    writer.add_uint32(f"{ARCH}.output_downsampling_factor", out_ds)
    writer.add_uint32(f"{ARCH}.chunk_frames", chunk_frames)
    writer.add_uint32(f"{ARCH}.left_context_frames", left_context_frames)
    writer.add_uint32(f"{ARCH}.pos_dim", pos_dim)
    writer.add_uint32(f"{ARCH}.num_freqs", num_freqs)

    writer.add_array(f"{ARCH}.num_encoder_layers", num_layers)
    writer.add_array(f"{ARCH}.downsampling_factor", ds_factors)
    writer.add_array(f"{ARCH}.encoder_dim", enc_dims)
    writer.add_array(f"{ARCH}.feedforward_dim", ff_dims)
    writer.add_array(f"{ARCH}.num_heads", num_heads)
    writer.add_array(f"{ARCH}.query_head_dim", query_head_dims)
    writer.add_array(f"{ARCH}.value_head_dim", value_head_dims)
    writer.add_array(f"{ARCH}.pos_head_dim", pos_head_dims)
    writer.add_array(f"{ARCH}.cnn_module_kernel", cnn_kernels)

    emitter = _Emitter(writer, outtype)
    _emit_subsampling(emitter, state, arch)
    if arch == "zipformer":
        _emit_zipformer_encoder(emitter, state, n_stacks, num_layers, ds_factors)
    else:
        _emit_zapformer_encoder(emitter, state, n_stacks, num_layers, cnn_kernels, proj_already_folded)
    dec_info = _emit_decoder_and_joiner(emitter, state, vocab_size)

    writer.add_uint32(f"{ARCH}.vocab_size", vocab_size)
    writer.add_uint32(f"{ARCH}.blank_id", blank_id)
    writer.add_uint32(f"{ARCH}.decoder_dim", decoder_dim)
    writer.add_uint32(f"{ARCH}.joiner_dim", joiner_dim)
    writer.add_uint32(f"{ARCH}.encoder_out_dim", encoder_out_dim)
    writer.add_uint32(f"{ARCH}.context_size", context_size)
    writer.add_uint32(f"{ARCH}.dec_conv2_k", dec_info["dec_conv2_k"])
    writer.add_uint32(f"{ARCH}.dec_lstm_hidden", dec_info["dec_lstm_hidden"])
    writer.add_uint32(f"{ARCH}.num_durations", dec_info["num_durations"])
    if dec_info["num_durations"] > 0:
        writer.add_array(f"{ARCH}.tdt_durations", list(range(dec_info["num_durations"])))

    writer.add_uint32(f"{ARCH}.n_langs", n_langs)
    writer.add_uint32(f"{ARCH}.shared_vocab", shared_vocab)
    writer.add_uint32(f"{ARCH}.lang_vocab_size", lang_vocab_size)
    writer.add_bool(f"{ARCH}.first_block_all", first_block_all)
    writer.add_array(f"{ARCH}.langs", langs)
    writer.add_array(f"{ARCH}.lang_own", lang_own)
    writer.add_array(f"{ARCH}.lang_full_stop", lang_full_stop)
    writer.add_array(f"{ARCH}.lang_quotes", lang_quotes)
    writer.add_array(f"{ARCH}.lang_units", lang_units)
    writer.add_array(f"{ARCH}.lang_ends", lang_ends)
    writer.add_array(f"{ARCH}.lang_trim", lang_trim)
    writer.add_token_list(tokens)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    size_mb = outfile.stat().st_size / (1024 * 1024)
    print(
        f"wrote {outfile} ({size_mb:.2f} MiB, arch={arch}, outtype={outtype}, "
        f"tensors={len(emitter.names)}, langs={langs}, "
        f"tdt={dec_info['num_durations'] > 0}, conv2={dec_info['dec_conv2_k']}, "
        f"lstm={dec_info['dec_lstm_hidden']}, proj_folded={'kept' if proj_already_folded else 'applied'})"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path, help="HF float32 checkpoint directory or .tzf/.tzf.gz file")
    ap.add_argument("--outtype", choices=tuple(OUTTYPES.keys()), default="q8_0")
    ap.add_argument("--outfile", type=Path, default=None, help="Output .gguf path")
    args = ap.parse_args()

    if args.outfile is None:
        stem = args.source.name
        for suf in (".tzf.gz", ".tzf"):
            if stem.endswith(suf):
                stem = stem[: -len(suf)]
        args.outfile = Path(f"tinyasr-{stem}.{args.outtype}.gguf")

    convert(args.source, args.outfile, args.outtype)


if __name__ == "__main__":
    main()
