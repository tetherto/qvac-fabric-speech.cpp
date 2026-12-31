#!/usr/bin/env python3
"""Dump PyTorch reference fixtures for `test-tinyasr-parity`.

Runs the Apache-2.0 PyTorch model from `TelegramMessenger/TinyASR` (`train/`,
supporting both upstream `train/zipformer_v9a` / `train/zapformer_v10` and
flat `zipformer` / `zapformer` layouts) on a 16 kHz mono WAV file and writes:
  - fbank.f32        raw float32 [T_fbank, 80] Lhotse/Kaldi log-mel features
  - encoder_out.f32  raw float32 [T_enc, D_enc] encoder output
  - meta.txt         T_fbank / T_enc / D_enc / lang_id / chunk_size
  - wav.wav          copy of the input 16 kHz mono WAV

Example:
  python engines/parakeet/scripts/dump-tinyasr-reference.py \\
    --tinyasr-train-dir /path/to/TinyASR/train \\
    --checkpoint /path/to/checkpoints/float32/en-es-it-pt \\
    --wav engines/parakeet/test/samples/jfk.wav \\
    --lang 0 --out /tmp/tinyasr-ref/zip-en
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
import shutil
import sys
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch


def load_wav_mono_f32(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    if sw != 2:
        raise SystemExit(f"expected 16-bit PCM WAV, got {sw * 8}-bit: {path}")
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        pcm = pcm.reshape(-1, ch).mean(axis=1)
    return pcm, sr


def _resolve_arch(cfg: dict, sd: dict[str, torch.Tensor]) -> str:
    raw = str(cfg.get("architecture") or cfg.get("arch") or cfg.get("text_config", {}).get("arch") or "").lower()
    if raw in ("zipformer", "zapformer"):
        return raw
    if "encoder.encoders.0.proj.weight" in sd or cfg.get("runtime_config", {}).get("arch", 0) == 1:
        return "zapformer"
    return "zipformer"


def _load_model_builder(train_dir: Path, arch: str):
    candidates = (
        ["zipformer_v9a", "zipformer"]
        if arch == "zipformer"
        else ["zapformer_v10", "zapformer"]
    )
    tried: list[str] = []
    for sub in candidates:
        sub_dir = train_dir / sub
        if sub_dir.is_dir():
            sys.path.insert(0, str(sub_dir))
            for mod_name in ("train", "model"):
                if (sub_dir / f"{mod_name}.py").is_file():
                    mod = importlib.import_module(mod_name)
                    if hasattr(mod, "get_model"):
                        return mod.get_model
                    tried.append(f"{sub}/{mod_name}.py (no get_model)")
        try:
            mod = importlib.import_module(f"{sub}.model")
            if hasattr(mod, "get_model"):
                return mod.get_model
        except ImportError:
            tried.append(f"{sub}.model")
    raise SystemExit(
        f"cannot locate get_model() for arch={arch!r} under {train_dir}; tried {', '.join(tried)}"
    )


def _build_params_namespace(cfg: dict, arch: str, chunk_size: int) -> SimpleNamespace:
    rcfg = cfg.get("runtime_config", {})
    n_stacks = int(rcfg.get("n_stacks", 6 if arch == "zipformer" else 4))
    stack_list = lambda key, default=0: ",".join(
        str(rcfg.get(f"{key}.{s}", default)) for s in range(n_stacks)
    )
    return SimpleNamespace(
        vocab_size=int(rcfg.get("vocab", 0)),
        blank_id=int(rcfg.get("blank", 0)),
        context_size=int(rcfg.get("context", 2)),
        decoder_dim=int(rcfg.get("decoder_dim", 512)),
        joiner_dim=int(rcfg.get("joiner_dim", 512)),
        feature_dim=80,
        causal=True,
        chunk_size=str(chunk_size) if chunk_size > 0 else "-1",
        left_context_frames=str(rcfg.get("left_context", 128)),
        num_encoder_layers=stack_list("num_encoder_layers", 2),
        downsampling_factor=stack_list("downsampling_factor", 1),
        encoder_dim=stack_list("encoder_dim", 256),
        feedforward_dim=stack_list("feedforward_dim", 512),
        num_heads=stack_list("num_heads", 4),
        query_head_dim=stack_list("query_head_dim", 32),
        value_head_dim=stack_list("value_head_dim", 12),
        pos_head_dim=stack_list("pos_head_dim", 4),
        pos_dim=int(rcfg.get("pos_dim", 48)),
        cnn_module_kernel=stack_list("cnn_module_kernel", 31),
        n_langs=int(rcfg.get("n_langs", 1)),
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Dump TinyASR PyTorch parity fixtures")
    ap.add_argument("--tinyasr-train-dir", type=Path, required=True,
                    help="Path to the Apache-2.0 TelegramMessenger/TinyASR `train/` directory")
    ap.add_argument("--checkpoint", type=Path, required=True,
                    help="Path to a Hugging Face float32 checkpoint dir (config.json + model.safetensors)")
    ap.add_argument("--wav", type=Path, required=True, help="16 kHz mono PCM16 WAV file")
    ap.add_argument("--lang", type=int, default=0, help="Language index (default: 0)")
    ap.add_argument("--chunk-size", type=int, default=-1,
                    help="Optional causal chunk size (-1 for full offline context)")
    ap.add_argument("--out", type=Path, required=True, help="Output directory for reference fixtures")
    args = ap.parse_args()

    train_dir = args.tinyasr_train_dir.resolve()
    if not train_dir.is_dir():
        raise SystemExit(f"train dir not found: {train_dir}")
    sys.path.insert(0, str(train_dir))

    from lhotse.features.kaldi.extractors import Fbank, FbankConfig  # type: ignore
    from safetensors.torch import load_file  # type: ignore

    ckpt = args.checkpoint.resolve()
    cfg = json.loads((ckpt / "config.json").read_text(encoding="utf-8"))
    st_path = ckpt / "model.safetensors"
    if not st_path.is_file():
        st_path = ckpt / "model.dequantized.safetensors"
    if not st_path.is_file():
        raise SystemExit(f"no safetensors file found in {ckpt}")

    pcm, sr = load_wav_mono_f32(args.wav)
    if sr != 16000:
        raise SystemExit(f"expected 16000 Hz WAV, got {sr} Hz")

    fb = Fbank(FbankConfig(num_mel_bins=80))
    feats = fb.extract(pcm, sampling_rate=16000).astype(np.float32)

    sd = load_file(str(st_path), device="cpu")
    arch = _resolve_arch(cfg, sd)
    get_model = _load_model_builder(train_dir, arch)

    try:
        model = get_model(cfg)
    except (TypeError, AttributeError, KeyError):
        model = get_model(_build_params_namespace(cfg, arch, args.chunk_size))
    model.load_state_dict(sd, strict=True)
    model.eval()

    with torch.no_grad():
        x = torch.from_numpy(feats).unsqueeze(0)
        x_lens = torch.tensor([feats.shape[0]], dtype=torch.long)
        lang_ids = torch.tensor([args.lang], dtype=torch.long)
        sig = inspect.signature(model.forward_encoder)
        kwargs: dict = {}
        if "lang_ids" in sig.parameters:
            kwargs["lang_ids"] = lang_ids
        elif hasattr(model, "_v5_lang"):
            model._v5_lang = lang_ids
        if "chunk_size" in sig.parameters:
            kwargs["chunk_size"] = args.chunk_size
        enc_out, enc_lens = model.forward_encoder(x, x_lens, **kwargs)
        enc_np = enc_out[0, : int(enc_lens[0])].contiguous().cpu().numpy().astype(np.float32)

    args.out.mkdir(parents=True, exist_ok=True)
    feats.tofile(args.out / "fbank.f32")
    enc_np.tofile(args.out / "encoder_out.f32")
    (args.out / "meta.txt").write_text(
        f"{feats.shape[0]}\n{enc_np.shape[0]}\n{enc_np.shape[1]}\n{args.lang}\n{args.chunk_size}\n",
        encoding="utf-8",
    )
    shutil.copy2(args.wav, args.out / "wav.wav")
    print(f"wrote {args.out} (arch={arch}, fbank={feats.shape}, enc_out={enc_np.shape})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
