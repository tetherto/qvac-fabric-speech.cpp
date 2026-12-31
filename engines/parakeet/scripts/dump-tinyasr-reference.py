#!/usr/bin/env python3
"""Dump PyTorch reference fixtures for `test-tinyasr-parity`.

Runs the Apache-2.0 PyTorch model from `TelegramMessenger/TinyASR` (`train/`)
on a 16 kHz mono WAV file and writes:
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
import json
import shutil
import sys
import wave
from pathlib import Path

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

    arch = cfg.get("arch", "zipformer")
    sd = load_file(str(st_path), device="cpu")

    if arch == "zipformer":
        from zipformer.model import get_model  # type: ignore
    elif arch == "zapformer":
        from zapformer.model import get_model  # type: ignore
    else:
        raise SystemExit(f"unsupported arch: {arch}")

    model = get_model(cfg)
    model.load_state_dict(sd, strict=True)
    model.eval()

    with torch.no_grad():
        x = torch.from_numpy(feats).unsqueeze(0)
        x_lens = torch.tensor([feats.shape[0]], dtype=torch.long)
        lang_ids = torch.tensor([args.lang], dtype=torch.long)
        if arch == "zipformer":
            enc_out, enc_lens = model.forward_encoder(
                x, x_lens, lang_ids=lang_ids, chunk_size=args.chunk_size
            )
        else:
            enc_out, enc_lens = model.forward_encoder(
                x, x_lens, lang_ids=lang_ids, chunk_size=args.chunk_size
            )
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
