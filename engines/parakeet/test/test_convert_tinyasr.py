#!/usr/bin/env python3
"""Unit tests for scripts/convert-tinyasr-to-gguf.py.

Fabricates tiny Zipformer2 and Zapformer checkpoints in both HF float32
safetensors format (training layout) and shipped TZF format (.tzf.gz, runtime
layout), converts each across f32/f16/q8_0/q4_0, and validates:
  - GGUF metadata, tensor census, max tensor name length (<64), token table
  - Exact parity of Zapformer stack projection scale folding between
    training-layout safetensors and runtime-layout .tzf.gz
  - Zipformer default first_block_all=True vs Zapformer explicit first_block_all

Skips cleanly when numpy or gguf are not installed in the Python interpreter.
"""
from __future__ import annotations

import gzip
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

try:
    import gguf
    import numpy as np
except ImportError as err:
    print(f"SKIP: {err.name} is not installed")
    sys.exit(0)

CONVERTER = Path(__file__).resolve().parent.parent / "scripts" / "convert-tinyasr-to-gguf.py"


def _write_safetensors(path: Path, tensors: dict[str, np.ndarray], metadata: dict[str, str] | None = None) -> None:
    header: dict = {}
    if metadata:
        header["__metadata__"] = metadata
    blobs = []
    offset = 0
    for name, arr in tensors.items():
        data = np.ascontiguousarray(arr, dtype=np.float32).tobytes()
        header[name] = {
            "dtype": "F32",
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(data)],
        }
        blobs.append(data)
        offset += len(data)
    hbytes = json.dumps(header).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hbytes)))
        f.write(hbytes)
        for b in blobs:
            f.write(b)


def _pack_tzf_quant(arr: np.ndarray, bits: int, group: int, scale_type: int) -> tuple[bytes, bytes, np.ndarray]:
    """Pack a float32 tensor into TZF kind==1 quantized storage and return (qbytes, sbytes, dequant_ref)."""
    a = np.ascontiguousarray(arr, dtype=np.float32)
    rows = a.shape[0]
    cols = int(np.prod(a.shape[1:])) if a.ndim > 1 else 1
    padded = ((cols + group - 1) // group) * group
    mat = np.zeros((rows, padded), dtype=np.float32)
    mat[:, :cols] = a.reshape(rows, cols)
    blocks = mat.reshape(-1, group)
    qmax = 127.0 if bits == 8 else 7.0
    max_abs = np.max(np.abs(blocks), axis=1)
    scales_f32 = np.where(max_abs > 0.0, max_abs / qmax, 1.0).astype(np.float32)
    if scale_type == 1:
        scales_stored = scales_f32.astype("<f2")
        scales_eff = scales_stored.astype(np.float32)
    else:
        scales_stored = scales_f32.astype("<f4")
        scales_eff = scales_stored
    q = np.clip(np.round(blocks / scales_eff[:, None]), -qmax, qmax).astype(np.int32)
    if bits == 8:
        qbytes = q.astype(np.int8).tobytes()
    elif bits == 4:
        flat = (q.reshape(-1) + 8).astype(np.uint8)
        if len(flat) % 2:
            flat = np.concatenate([flat, np.array([8], dtype=np.uint8)])
        packed = (flat[0::2] & 0x0F) | ((flat[1::2] & 0x0F) << 4)
        qbytes = packed.tobytes()
    else:
        raise ValueError(bits)
    dequant = (q.astype(np.float32) * scales_eff[:, None]).reshape(rows, padded)[:, :cols].copy().reshape(a.shape)
    return qbytes, scales_stored.tobytes(), dequant


def _write_tzf_gz(path: Path, magic: bytes, rcfg: dict[str, int], tcfg: dict[str, str],
                  tensors: dict[str, np.ndarray], tokens: list[str],
                  quant_specs: dict[str, tuple[int, int, int]] | None = None) -> dict[str, np.ndarray]:
    """Write a .tzf.gz file (supporting both kind=0 F32 and kind=1 INT4/INT8 packed tensors).
    Returns the exact expected float32 dequantized tensors.
    """
    buf = bytearray(magic)
    expected: dict[str, np.ndarray] = {}
    def w_str(s: str) -> None:
        b = s.encode("utf-8")
        buf.extend(struct.pack("<H", len(b)))
        buf.extend(b)
    def align4() -> None:
        rem = len(buf) & 3
        if rem:
            buf.extend(b"\x00" * (4 - rem))

    buf.extend(struct.pack("<I", len(rcfg)))
    for k, v in rcfg.items():
        w_str(k)
        buf.extend(struct.pack("<i", int(v)))
    buf.extend(struct.pack("<I", len(tcfg)))
    for k, v in tcfg.items():
        w_str(k)
        w_str(v)
    buf.extend(struct.pack("<I", len(tensors)))
    for k, arr in tensors.items():
        a = np.ascontiguousarray(arr, dtype=np.float32)
        w_str(k)
        spec = (quant_specs or {}).get(k)
        if spec is None:
            buf.extend(struct.pack("<BB", 0, a.ndim))
            for d in a.shape:
                buf.extend(struct.pack("<I", d))
            align4()
            buf.extend(a.tobytes())
            expected[k] = a
        else:
            bits, group, scale_type = spec
            qbytes, sbytes, deq = _pack_tzf_quant(a, bits, group, scale_type)
            buf.extend(struct.pack("<BB", 1, a.ndim))
            for d in a.shape:
                buf.extend(struct.pack("<I", d))
            buf.extend(struct.pack("<BIB", bits, group, scale_type))
            align4()
            buf.extend(qbytes)
            align4()
            buf.extend(sbytes)
            expected[k] = deq
    buf.extend(struct.pack("<I", len(tokens)))
    for p in tokens:
        w_str(p)
    with gzip.open(path, "wb") as f:
        f.write(buf)
    return expected


def _rng_arr(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    return rng.normal(0.0, 0.05, size=shape).astype(np.float32)


def _make_zipformer_state(rng: np.random.Generator) -> tuple[dict, dict[str, np.ndarray], list[str]]:
    d0, d1 = 32, 64
    vocab = 32 + 2 * 32
    dec_d, join_d = 32, 32
    rcfg = {
        "shared": 32, "lang_size": 32, "n_langs": 2, "vocab": vocab,
        "pos_dim": 16, "decoder_dim": dec_d, "joiner_dim": join_d,
        "context": 2, "blank": 0, "left_context": 16, "chunk": 8, "n_stacks": 2,
        "num_encoder_layers.0": 1, "num_encoder_layers.1": 1,
        "downsampling_factor.0": 1, "downsampling_factor.1": 2,
        "encoder_dim.0": d0, "encoder_dim.1": d1,
        "feedforward_dim.0": 64, "feedforward_dim.1": 128,
        "num_heads.0": 2, "num_heads.1": 2,
        "query_head_dim.0": 16, "query_head_dim.1": 16,
        "value_head_dim.0": 16, "value_head_dim.1": 16,
        "pos_head_dim.0": 4, "pos_head_dim.1": 4,
        "cnn_module_kernel.0": 5, "cnn_module_kernel.1": 5,
    }
    tcfg = {"lang.0": "en", "lang.1": "it"}
    sd: dict[str, np.ndarray] = {
        "encoder_embed.conv.0.weight": _rng_arr(rng, (8, 1, 3, 3)),
        "encoder_embed.conv.0.bias": _rng_arr(rng, (8,)),
        "encoder_embed.conv.4.weight": _rng_arr(rng, (32, 8, 3, 3)),
        "encoder_embed.conv.4.bias": _rng_arr(rng, (32,)),
        "encoder_embed.conv.7.weight": _rng_arr(rng, (128, 32, 3, 3)),
        "encoder_embed.conv.7.bias": _rng_arr(rng, (128,)),
        "encoder_embed.convnext.depthwise_conv.weight": _rng_arr(rng, (128, 1, 7, 7)),
        "encoder_embed.convnext.depthwise_conv.bias": _rng_arr(rng, (128,)),
        "encoder_embed.convnext.pointwise_conv1.weight": _rng_arr(rng, (384, 128, 1, 1)),
        "encoder_embed.convnext.pointwise_conv1.bias": _rng_arr(rng, (384,)),
        "encoder_embed.convnext.pointwise_conv2.weight": _rng_arr(rng, (128, 384, 1, 1)),
        "encoder_embed.convnext.pointwise_conv2.bias": _rng_arr(rng, (128,)),
        "encoder_embed.out.weight": _rng_arr(rng, (d0, 2432)),
        "encoder_embed.out.bias": _rng_arr(rng, (d0,)),
        "encoder_embed.out_norm.bias": _rng_arr(rng, (d0,)),
        "encoder_embed.out_norm.log_scale": np.array(0.0, dtype=np.float32),
        "encoder.downsample_output.bias": _rng_arr(rng, (2,)),
        "lang_embed.weight": _rng_arr(rng, (2, d0)),
        "decoder.embedding.weight": _rng_arr(rng, (vocab, dec_d)),
        "decoder.conv.weight": _rng_arr(rng, (dec_d, 4, 2)),
        "joiner.encoder_proj.weight": _rng_arr(rng, (join_d, d1)),
        "joiner.encoder_proj.bias": _rng_arr(rng, (join_d,)),
        "joiner.decoder_proj.weight": _rng_arr(rng, (join_d, dec_d)),
        "joiner.decoder_proj.bias": _rng_arr(rng, (join_d,)),
        "joiner.output_linear.weight": _rng_arr(rng, (vocab, join_d)),
        "joiner.output_linear.bias": _rng_arr(rng, (vocab,)),
    }
    for s, (d, ds, ff) in enumerate([(d0, 1, 64), (d1, 2, 128)]):
        if ds > 1:
            sd[f"encoder.encoders.{s}.downsample.bias"] = _rng_arr(rng, (ds,))
            sd[f"encoder.encoders.{s}.out_combiner.bypass_scale"] = _rng_arr(rng, (d,))
            lp = f"encoder.encoders.{s}.encoder.layers.0"
        else:
            lp = f"encoder.encoders.{s}.layers.0"
        sd[f"{lp}.self_attn_weights.in_proj.weight"] = _rng_arr(rng, (2 * 32 + 8, d))
        sd[f"{lp}.self_attn_weights.in_proj.bias"] = _rng_arr(rng, (2 * 32 + 8,))
        sd[f"{lp}.self_attn_weights.linear_pos.weight"] = _rng_arr(rng, (8, 16))
        for si in (1, 2):
            sd[f"{lp}.self_attn{si}.in_proj.weight"] = _rng_arr(rng, (32, d))
            sd[f"{lp}.self_attn{si}.in_proj.bias"] = _rng_arr(rng, (32,))
            sd[f"{lp}.self_attn{si}.out_proj.weight"] = _rng_arr(rng, (d, 32))
            sd[f"{lp}.self_attn{si}.out_proj.bias"] = _rng_arr(rng, (d,))
        na_h = 3 * d // 4
        sd[f"{lp}.nonlin_attention.in_proj.weight"] = _rng_arr(rng, (3 * na_h, d))
        sd[f"{lp}.nonlin_attention.in_proj.bias"] = _rng_arr(rng, (3 * na_h,))
        sd[f"{lp}.nonlin_attention.out_proj.weight"] = _rng_arr(rng, (d, na_h))
        sd[f"{lp}.nonlin_attention.out_proj.bias"] = _rng_arr(rng, (d,))
        for fi, fh in enumerate([3 * ff // 4, ff, 5 * ff // 4], start=1):
            sd[f"{lp}.feed_forward{fi}.in_proj.weight"] = _rng_arr(rng, (fh, d))
            sd[f"{lp}.feed_forward{fi}.in_proj.bias"] = _rng_arr(rng, (fh,))
            sd[f"{lp}.feed_forward{fi}.out_proj.weight"] = _rng_arr(rng, (d, fh))
            sd[f"{lp}.feed_forward{fi}.out_proj.bias"] = _rng_arr(rng, (d,))
        for ci in (1, 2):
            cp = f"{lp}.conv_module{ci}"
            sd[f"{cp}.in_proj.weight"] = _rng_arr(rng, (2 * d, d))
            sd[f"{cp}.in_proj.bias"] = _rng_arr(rng, (2 * d,))
            sd[f"{cp}.depthwise_conv.causal_conv.weight"] = _rng_arr(rng, (d, 1, 3))
            sd[f"{cp}.depthwise_conv.causal_conv.bias"] = _rng_arr(rng, (d,))
            sd[f"{cp}.depthwise_conv.chunkwise_conv.weight"] = _rng_arr(rng, (d, 1, 5))
            sd[f"{cp}.depthwise_conv.chunkwise_conv.bias"] = _rng_arr(rng, (d,))
            sd[f"{cp}.depthwise_conv.chunkwise_conv_scale"] = _rng_arr(rng, (2, d, 5))
            sd[f"{cp}.out_proj.weight"] = _rng_arr(rng, (d, d))
            sd[f"{cp}.out_proj.bias"] = _rng_arr(rng, (d,))
        sd[f"{lp}.norm.bias"] = _rng_arr(rng, (d,))
        sd[f"{lp}.norm.log_scale"] = np.array(0.0, dtype=np.float32)
        sd[f"{lp}.bypass_mid.bypass_scale"] = _rng_arr(rng, (d,))
        sd[f"{lp}.bypass.bypass_scale"] = _rng_arr(rng, (d,))

    tokens = ["<blk>", "<sos/eos>", "<unk>", "▁"] + [f"t{i}" for i in range(4, vocab)]
    cfg = {"format": "TZF3", "architecture": "zipformer", "runtime_config": rcfg, "text_config": tcfg}
    return cfg, sd, tokens


def _make_zapformer_state(rng: np.random.Generator) -> tuple[dict, dict[str, np.ndarray], list[str]]:
    d0, d1 = 32, 64
    vocab = 64
    dec_d, join_d = 32, 32
    rcfg = {
        "arch": 1, "n_stacks": 2, "output_downsampling_factor": 2,
        "left_context": 16, "chunk": 8, "context": 4, "dec_conv2_k": 3,
        "n_langs": 1, "shared": vocab, "lang_size": 0, "first_block_all": 1,
        "num_encoder_layers.0": 1, "num_encoder_layers.1": 1,
        "downsampling_factor.0": 1, "downsampling_factor.1": 2,
        "encoder_dim.0": d0, "encoder_dim.1": d1,
        "num_heads.0": 2, "num_heads.1": 2,
        "query_head_dim.0": 16, "query_head_dim.1": 16,
        "value_head_dim.0": 16, "value_head_dim.1": 16,
        "pos_head_dim.0": 4, "pos_head_dim.1": 4,
        "cnn_module_kernel.0": 5, "cnn_module_kernel.1": 0,
    }
    tcfg = {"arch": "zapformer", "lang.0": "ja"}
    sd: dict[str, np.ndarray] = {
        "encoder_embed.conv.0.weight": _rng_arr(rng, (16, 1, 3, 3)),
        "encoder_embed.conv.0.bias": _rng_arr(rng, (16,)),
        "encoder_embed.conv.3.weight": _rng_arr(rng, (64, 16, 3, 3)),
        "encoder_embed.conv.3.bias": _rng_arr(rng, (64,)),
        "encoder_embed.conv.5.weight": _rng_arr(rng, (128, 64, 3, 3)),
        "encoder_embed.conv.5.bias": _rng_arr(rng, (128,)),
        "encoder_embed.convnext.depthwise_conv.weight": _rng_arr(rng, (128, 1, 7, 7)),
        "encoder_embed.convnext.depthwise_conv.bias": _rng_arr(rng, (128,)),
        "encoder_embed.convnext.pointwise_conv1.weight": _rng_arr(rng, (384, 128, 1, 1)),
        "encoder_embed.convnext.pointwise_conv1.bias": _rng_arr(rng, (384,)),
        "encoder_embed.convnext.pointwise_conv2.weight": _rng_arr(rng, (128, 384, 1, 1)),
        "encoder_embed.convnext.pointwise_conv2.bias": _rng_arr(rng, (128,)),
        "encoder_embed.out.weight": _rng_arr(rng, (d0, 2432)),
        "encoder_embed.out.bias": _rng_arr(rng, (d0,)),
        "encoder.out_norm.scale": np.array([0.5], dtype=np.float32),
        "encoder.out_norm.eps": np.array([0.1], dtype=np.float32),
        "decoder.embedding.weight": _rng_arr(rng, (vocab, dec_d)),
        "decoder.conv.weight": _rng_arr(rng, (dec_d, 4, 2)),
        "decoder.conv2_dw.weight": _rng_arr(rng, (dec_d, 1, 3)),
        "decoder.conv2_dw.bias": _rng_arr(rng, (dec_d,)),
        "decoder.conv2_in.weight": _rng_arr(rng, (dec_d, dec_d)),
        "decoder.conv2_in.bias": _rng_arr(rng, (dec_d,)),
        "decoder.conv2_out.weight": _rng_arr(rng, (dec_d, dec_d // 2)),
        "decoder.conv2_gate.g": np.array([0.2], dtype=np.float32),
        "joiner.encoder_proj.weight": _rng_arr(rng, (join_d, d0 * 2)),
        "joiner.encoder_proj.bias": _rng_arr(rng, (join_d,)),
        "joiner.decoder_proj.weight": _rng_arr(rng, (join_d, dec_d)),
        "joiner.decoder_proj.bias": _rng_arr(rng, (join_d,)),
        "joiner.output_linear.weight": _rng_arr(rng, (vocab, join_d)),
        "joiner.output_linear.bias": _rng_arr(rng, (vocab,)),
        "joiner.duration_linear.weight": _rng_arr(rng, (5, join_d)),
        "joiner.duration_linear.bias": _rng_arr(rng, (5,)),
    }
    for s, (d, ds, k) in enumerate([(d0, 1, 5), (d1, 2, 0)]):
        sb = f"encoder.encoders.{s}"
        sd[f"{sb}.proj.weight"] = _rng_arr(rng, (d, d0 * ds))
        sd[f"{sb}.residual_scales"] = np.array([-0.8, 0.7], dtype=np.float32)
        sd[f"{sb}.input_scale"] = np.array([1.0], dtype=np.float32)
        lp = f"{sb}.layers.0"
        sd[f"{lp}.feed_forward1.in_proj.weight"] = _rng_arr(rng, (d * 2, d))
        sd[f"{lp}.feed_forward1.in_proj.bias"] = _rng_arr(rng, (d * 2,))
        sd[f"{lp}.feed_forward1.out_proj.weight"] = _rng_arr(rng, (d, d * 2))
        sd[f"{lp}.feed_forward1.out_proj.bias"] = _rng_arr(rng, (d,))
        sd[f"{lp}.self_attn.in_norm.scale"] = np.array([0.5], dtype=np.float32)
        sd[f"{lp}.self_attn.in_norm.eps"] = np.array([0.1], dtype=np.float32)
        sd[f"{lp}.self_attn.qkp_in_proj.weight"] = _rng_arr(rng, (72, d))
        sd[f"{lp}.self_attn.qkp_in_proj.bias"] = _rng_arr(rng, (72,))
        sd[f"{lp}.self_attn.rel_pos.weight"] = _rng_arr(rng, (2, 4, 32))
        sd[f"{lp}.self_attn.vg_in_proj.weight"] = _rng_arr(rng, (96, d))
        sd[f"{lp}.self_attn.vg_in_proj.bias"] = _rng_arr(rng, (96,))
        sd[f"{lp}.self_attn.weighted_mean.weights"] = _rng_arr(rng, (32,))
        sd[f"{lp}.self_attn.out_proj.weight"] = _rng_arr(rng, (d, 32))
        sd[f"{lp}.self_attn.out_proj.bias"] = _rng_arr(rng, (d,))
        if k > 0:
            sd[f"{lp}.conv_module.in_proj.weight"] = _rng_arr(rng, (2 * d, d))
            sd[f"{lp}.conv_module.in_proj.bias"] = _rng_arr(rng, (2 * d,))
            sd[f"{lp}.conv_module.depthwise_conv.weight"] = _rng_arr(rng, (d, 1, k))
            sd[f"{lp}.conv_module.weighted_mean.weights"] = _rng_arr(rng, (d,))
            sd[f"{lp}.conv_module.out_proj.weight"] = _rng_arr(rng, (d, d))
            sd[f"{lp}.conv_module.out_proj.bias"] = _rng_arr(rng, (d,))
            sd[f"{lp}.feed_forward2.in_proj.weight"] = _rng_arr(rng, (d * 2, d))
            sd[f"{lp}.feed_forward2.in_proj.bias"] = _rng_arr(rng, (d * 2,))
            sd[f"{lp}.feed_forward2.out_proj.weight"] = _rng_arr(rng, (d, d * 2))
            sd[f"{lp}.feed_forward2.out_proj.bias"] = _rng_arr(rng, (d,))
        sd[f"{lp}.norm.scale"] = np.array([0.5], dtype=np.float32)
        sd[f"{lp}.norm.offset"] = np.array([0.01], dtype=np.float32)
        sd[f"{lp}.norm.ballast_rms"] = np.array([0.1], dtype=np.float32)
        sd[f"{lp}.norm.ballast_frames"] = np.array([0.05], dtype=np.float32)

    tokens = ["<blk>", "<sos/eos>", "<unk>", "▁"] + [f"j{i}" for i in range(4, vocab)]
    cfg = {"format": "TZF7", "architecture": "zapformer", "runtime_config": rcfg, "text_config": tcfg}
    return cfg, sd, tokens


def _run_conv(src: Path, out: Path, outtype: str) -> gguf.GGUFReader:
    subprocess.run(
        [sys.executable, str(CONVERTER), str(src), "--outtype", outtype, "--outfile", str(out)],
        check=True,
    )
    return gguf.GGUFReader(str(out))


def main() -> None:
    rng = np.random.default_rng(42)
    with tempfile.TemporaryDirectory(prefix="tinyasr-conv-test-") as td:
        root = Path(td)

        # 1. Zipformer: .tzf.gz -> f32 / f16 / q8_0 / q4_0 + sensitivity split & exact tensor types
        z_cfg, z_sd, z_tok = _make_zipformer_state(rng)
        z_tzf = root / "zip.tzf.gz"
        _write_tzf_gz(z_tzf, b"TZF3", z_cfg["runtime_config"], z_cfg["text_config"], z_sd, z_tok)
        readers_z: dict[str, gguf.GGUFReader] = {}
        for ot in ("f32", "f16", "q8_0", "q4_0"):
            r = _run_conv(z_tzf, root / f"zip.{ot}.gguf", ot)
            assert r.get_field("tinyasr.arch").contents() == "zipformer"
            assert r.get_field("tinyasr.first_block_all").contents() is True
            assert len(r.tensors) > 50
            for t in r.tensors:
                assert len(t.name) < 64, t.name
            readers_z[ot] = r

        # Check exact tensor types on f16, q8_0, q4_0 (including Q4_0 vs Q8_0 sensitivity split).
        z_q4_types = {t.name: t.tensor_type for t in readers_z["q4_0"].tensors}
        z_q8_types = {t.name: t.tensor_type for t in readers_z["q8_0"].tensors}
        z_f16_types = {t.name: t.tensor_type for t in readers_z["f16"].tensors}
        # Large encoder FFN linear (>= 64 rows, cols % 32 == 0) uses Q4_0 in q4_0 mode, Q8_0 in q8_0, F16 in f16.
        assert z_q4_types["enc.s1.l0.ff2.in.weight"] == gguf.GGMLQuantizationType.Q4_0
        assert z_q8_types["enc.s1.l0.ff2.in.weight"] == gguf.GGMLQuantizationType.Q8_0
        assert z_f16_types["enc.s1.l0.ff2.in.weight"] == gguf.GGMLQuantizationType.F16
        # High-precision matrices: dec.emb stays F16, join.out & enc_emb.cn.pw1 stay Q8_0 under --outtype q4_0.
        assert z_q4_types["dec.emb.weight"] == gguf.GGMLQuantizationType.F16
        assert z_q4_types["join.out.weight"] == gguf.GGMLQuantizationType.Q8_0
        assert z_q4_types["enc_emb.cn.pw1.weight"] == gguf.GGMLQuantizationType.Q8_0
        # Convolutions, norms, biases, and positional tables stay exact F32.
        for exact_name in ("enc_emb.conv0.weight", "enc.s0.l0.c1.dw_c.weight", "enc.s0.l0.norm.bias", "enc.s0.l0.aw.pos.weight"):
            assert z_q4_types[exact_name] == gguf.GGMLQuantizationType.F32, exact_name
            assert z_f16_types[exact_name] == gguf.GGMLQuantizationType.F32, exact_name

        # 2. Packed TZF kind==1 decoding: INT4 + INT8, F16 + F32 scales, non-group-multiple padded rows & multi-group rows
        quant_specs = {
            # cols=32, group=24 -> padded=48 (non-group-multiple padded row!), INT4 + F16 scales
            "encoder.encoders.0.layers.0.feed_forward2.in_proj.weight": (4, 24, 1),
            # cols=64, group=16 -> 4 groups per row, INT4 + F32 scales
            "encoder.encoders.1.encoder.layers.0.feed_forward2.in_proj.weight": (4, 16, 0),
            # cols=128, group=48 -> padded=144 (non-group-multiple!), INT8 + F16 scales
            "encoder_embed.convnext.pointwise_conv1.weight": (8, 48, 1),
            # cols=32, group=12 -> padded=36, INT8 + F32 scales
            "joiner.output_linear.weight": (8, 12, 0),
        }
        z_packed_tzf = root / "zip-packed.tzf.gz"
        expected_deq = _write_tzf_gz(
            z_packed_tzf, b"TZF6", z_cfg["runtime_config"], z_cfg["text_config"], z_sd, z_tok, quant_specs=quant_specs
        )
        r_packed = _run_conv(z_packed_tzf, root / "zip-packed.f32.gguf", "f32")
        packed_map = {t.name: t.data for t in r_packed.tensors}
        checks = [
            ("enc.s0.l0.ff2.in.weight", "encoder.encoders.0.layers.0.feed_forward2.in_proj.weight", 0.02),
            ("enc.s1.l0.ff2.in.weight", "encoder.encoders.1.encoder.layers.0.feed_forward2.in_proj.weight", 0.02),
            ("enc_emb.cn.pw1.weight", "encoder_embed.convnext.pointwise_conv1.weight", 0.002),
            ("join.out.weight", "joiner.output_linear.weight", 0.002),
        ]
        for gguf_name, src_name, max_err in checks:
            got = packed_map[gguf_name].reshape(expected_deq[src_name].shape)
            # Must match exact TZF kind==1 dequantization bit-for-bit (within f32 rounding)
            assert np.allclose(got, expected_deq[src_name], atol=1e-6), f"packed TZF decode mismatch on {gguf_name}"
            # And must stay close to original unquantized float weights
            orig = z_sd[src_name].reshape(expected_deq[src_name].shape)
            err = float(np.max(np.abs(got - orig)))
            assert err < max_err, f"packed TZF quant error too high on {gguf_name}: {err} >= {max_err}"

        # 3. Zapformer: compare HF training-layout safetensors vs runtime-layout .tzf.gz
        zap_cfg, zap_train_sd, zap_tok = _make_zapformer_state(rng)
        hf_dir = root / "zap-hf"
        hf_dir.mkdir()
        (hf_dir / "config.json").write_text(json.dumps(zap_cfg), encoding="utf-8")
        (hf_dir / "tokens.json").write_text(json.dumps(zap_tok), encoding="utf-8")
        _write_safetensors(hf_dir / "model.safetensors", zap_train_sd, {"layout": "training"})

        # Build runtime TZF where proj.weight is already folded (as export_tzf_zapformer.py does)
        zap_rt_sd = {k: v.copy() for k, v in zap_train_sd.items()}
        for k, v in zap_rt_sd.items():
            if k.startswith("encoder.encoders.") and k.endswith(".proj.weight"):
                zap_rt_sd[k] = v * np.float32((v.shape[1] ** -0.5) / 0.3)
        zap_tzf = root / "zap.tzf.gz"
        _write_tzf_gz(zap_tzf, b"TZF7", zap_cfg["runtime_config"], zap_cfg["text_config"], zap_rt_sd, zap_tok)

        r_hf = _run_conv(hf_dir, root / "zap-hf.f32.gguf", "f32")
        r_tzf = _run_conv(zap_tzf, root / "zap-tzf.f32.gguf", "f32")
        assert r_hf.get_field("tinyasr.arch").contents() == "zapformer"
        assert r_hf.get_field("tinyasr.num_durations").contents() == 5

        hf_tensors = {t.name: t.data for t in r_hf.tensors}
        tzf_tensors = {t.name: t.data for t in r_tzf.tensors}
        assert set(hf_tensors.keys()) == set(tzf_tensors.keys())
        for name in hf_tensors:
            assert np.allclose(hf_tensors[name], tzf_tensors[name], atol=1e-6), f"mismatch on {name}"

        # Also test f16 / q8_0 / q4_0 Zapformer export and verify stack orthogonal proj stays F32
        for ot in ("f16", "q8_0", "q4_0"):
            rz = _run_conv(zap_tzf, root / f"zap.{ot}.gguf", ot)
            zt = {t.name: t.tensor_type for t in rz.tensors}
            assert zt["enc.s0.proj.weight"] == gguf.GGMLQuantizationType.F32
            assert zt["enc.s1.proj.weight"] == gguf.GGMLQuantizationType.F32
            assert zt["join.dur.weight"] == gguf.GGMLQuantizationType.F32
            if ot == "q4_0":
                assert zt["enc.s1.l0.ff1.in.weight"] == gguf.GGMLQuantizationType.Q4_0
                assert zt["join.out.weight"] == gguf.GGMLQuantizationType.Q8_0

    print("test-converter-tinyasr: ALL PASSED")


if __name__ == "__main__":
    main()
