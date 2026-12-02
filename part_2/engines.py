"""Synthesis engines with sequential loading.

Engine 1: Svara-TTS (Llama-3.2-3B + 7-band SNAC). Prompt format copied from the InterIIT-RIME fine-tuned repos'
          inference.py (`_build_clone_prompt`): [BOS] [SOH, 156939, ref_text, EOH, EOT] [SOA, SOS, ref SNAC, EOS, EOA, EOT]
          [SOH, 156939, target text, EOH, EOT, SOA, SOS] -> generate until EOS (128258).
Engine 2: IndicF5 (ai4bharat/IndicF5, trust_remote_code): ref 24 kHz WAV + ref_text + text -> 24 kHz audio.
"""
from __future__ import annotations

import logging
import math
import time
from pathlib import Path

import numpy as np
import torch

import audio_utils as au

CFG = au.CFG
log = logging.getLogger("rime.engines")

SOS, EOS_SPEECH, PAD, OFFSET = 128257, 128258, 128263, 128266
TOK_PER_S = 7 * 24000 / 2048          # 7 tokens per coarse SNAC frame, 11.72 frames/s


def _dtype(dev):
    return {"cuda": torch.bfloat16, "mps": torch.float16, "cpu": torch.float32}[dev]


class SvaraEngine:
    name = "svara"

    def __init__(self, repo: str):
        from snac import SNAC
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.repo, self.dev = repo, au.device()
        revision = au.model_revision(repo)
        load_kw = {"revision": revision} if revision else {}
        t0 = time.time()
        self.tok = AutoTokenizer.from_pretrained(repo, **load_kw)
        self.model = AutoModelForCausalLM.from_pretrained(repo, dtype=_dtype(self.dev), low_cpu_mem_usage=True,
                                                          **load_kw)
        self.int8 = bool(self.dev == "mps" and CFG["engines"]["svara"].get("mps_int8_weights", False))
        if self.int8:
            n = _quantize_linears_int8(self.model, self.dev, _dtype(self.dev))
            log.info(f"Svara: {n} Linear layers -> int8 weight-only (per-output-channel) on {self.dev}")
        self.model.to(self.dev).eval()
        snac_repo = CFG["engines"]["svara"]["snac_repo"]
        snac_revision = CFG["engines"]["svara"].get("snac_revision")
        snac_kw = {"revision": snac_revision} if snac_revision else {}
        self.snac = SNAC.from_pretrained(snac_repo, **snac_kw).to(self.dev).eval()
        self.load_s = time.time() - t0
        log.info(f"Svara {repo} loaded on {self.dev} ({_dtype(self.dev)}) in {self.load_s:.1f}s")

    def _ids(self, text):
        return self.tok(text, return_tensors="pt", add_special_tokens=False).input_ids

    def build_prompt(self, text: str, ref_tokens: list[int], ref_text: str | None) -> torch.Tensor:
        T = lambda x: torch.tensor([x], dtype=torch.long)
        blocks = [T([128000])]
        if ref_text and ref_text.strip():
            blocks.append(torch.cat([T([128259, 156939]), self._ids(ref_text), T([128260, 128009])], 1))
        blocks.append(torch.cat([T([128261, SOS]), T(list(ref_tokens)), T([EOS_SPEECH, 128262, 128009])], 1))
        blocks.append(torch.cat([T([128259, 156939]), self._ids(text), T([128260, 128009, 128261, SOS])], 1))
        return torch.cat(blocks, 1)

    def generate(self, text, ref_tokens, ref_text, *, temperature, top_p, repetition_penalty, seed, max_s):
        torch.manual_seed(seed); np.random.seed(seed)
        ids = self.build_prompt(text, ref_tokens, ref_text).to(self.dev)
        cap = CFG["engines"]["svara"].get("max_new_tokens")      # None = no fixed cap (2026-11-29, RUN_LOG.md)
        need = math.ceil(max_s * TOK_PER_S) + 70                    # per-text limit: 1.6 x expected duration
        max_new = int(need if cap is None else min(cap, need))
        t0 = time.time()
        with torch.no_grad():
            out = self.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new,
                                      do_sample=True, temperature=temperature, top_p=top_p,
                                      repetition_penalty=repetition_penalty, eos_token_id=EOS_SPEECH,
                                      pad_token_id=PAD)
        gen = out[0, ids.shape[1]:].tolist()
        hit_eos = EOS_SPEECH in gen
        raw_audio = [t for t in gen if t not in (EOS_SPEECH, PAD)]
        in_range = [t - OFFSET for t in raw_audio if OFFSET <= t < OFFSET + 7 * 4096]
        n_bad = len(raw_audio) - len(in_range)
        codes = in_range[: len(in_range) // 7 * 7]
        audio = self.decode(codes) if codes else np.zeros(0, np.float32)
        meta = {"prompt_tokens": int(ids.shape[1]), "new_tokens": len(gen), "gen_s": round(time.time() - t0, 2),
                "hit_eos": hit_eos, "non_audio_tokens": n_bad, "max_new_tokens": max_new,
                "weights": "int8 weight-only" if self.int8 else str(_dtype(self.dev))}
        if self.dev == "mps":
            torch.mps.empty_cache()
        return audio, codes, meta

    def decode(self, codes: list[int]) -> np.ndarray:
        lv = [[], [], []]
        for i in range(0, len(codes), 7):
            c = [codes[i + j] - j * 4096 for j in range(7)]
            if min(c) < 0 or max(c) >= 4096:      # out-of-band token; guard reports it, decoder skips the frame
                continue
            lv[0].append(c[0]); lv[1] += [c[1], c[4]]; lv[2] += [c[2], c[3], c[5], c[6]]
        if not lv[0]:
            return np.zeros(0, np.float32)
        h = [torch.tensor(x, dtype=torch.long, device=self.dev).unsqueeze(0) for x in lv]
        with torch.no_grad():
            y = self.snac.decode(h)
        return y.squeeze().float().cpu().numpy().astype(np.float32)

    def close(self):
        del self.model, self.snac
        au.free_memory()


class Int8Linear(torch.nn.Module):
    """Weight-only int8 Linear (symmetric, per-output-channel scale); activations stay FP16.
    Used ONLY on MPS (8 GB Mac): FP16 Svara (6.6 GB) cannot stay wired next to macOS -> MPS OOM (RUN_LOG.md).
    Matmul via torch._weight_int8pack_mm (supported on MPS/CPU)."""

    def __init__(self, lin: torch.nn.Linear, dev: str, dtype, chunk: int = 8192):
        super().__init__()
        W = lin.weight.detach()
        n_out, k_in = W.shape
        assert k_in % 32 == 0, f"int8pack_mm needs K % 32 == 0 (K={k_in})"
        n_pad = -(-n_out // 32) * 32                   # kernel needs N % 32 == 0 (lm_head: 156940 -> 156960 zero rows)
        wq = torch.zeros((n_pad, k_in), dtype=torch.int8)
        sc = torch.ones(n_pad, dtype=torch.float32)
        for i in range(0, n_out, chunk):               # chunked so the 157k x 3072 lm_head never upcasts at once
            j = min(i + chunk, n_out)
            w = W[i:j].float()
            s = (w.abs().amax(1) / 127).clamp(min=1e-8)
            wq[i:j] = torch.round(w / s[:, None]).clamp(-127, 127).to(torch.int8)
            sc[i:j] = s
        self.register_buffer("wq", wq.to(dev))
        self.register_buffer("scales", sc.to(dev, dtype))
        self.bias = None if lin.bias is None else torch.nn.Parameter(lin.bias.detach().to(dev, dtype), False)
        self.in_features, self.out_features = lin.in_features, lin.out_features

    def forward(self, x):
        sh = x.shape
        y = torch._weight_int8pack_mm(x.reshape(-1, sh[-1]).contiguous(), self.wq, self.scales)
        if y.shape[-1] != self.out_features:
            y = y[:, : self.out_features]
        if self.bias is not None:
            y = y + self.bias
        return y.reshape(*sh[:-1], self.out_features)


def _quantize_linears_int8(model, dev, dtype) -> int:
    """Replace every nn.Linear (incl. lm_head; the tied input embedding stays FP16) one at a time, freeing each FP16
    copy as it goes."""
    import gc
    names = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)]
    for n in names:
        parent, _, child = n.rpartition(".")
        par = model.get_submodule(parent) if parent else model
        setattr(par, child, Int8Linear(getattr(par, child), dev, dtype))
        gc.collect()
    return len(names)


def _patch_f5_duration() -> str:
    """f5_tts `infer_batch_process` predicts the output length as ref_len * len(gen.encode('utf-8')) /
    len(ref.encode('utf-8')). Devanagari/Tamil are 3 bytes/char vs 1 for Latin, so an English reference made Hindi/Tamil
    outputs ~2.5x too long (58-60 s for ta_07 with spk2_en; RUN_LOG.md). Replace both byte counts with
    `guards.char_count` (Unicode L/N/M), which is script-neutral. Only those two lines change; the source is
    re-compiled into the module so `infer_process` picks it up."""
    import inspect
    import textwrap
    import f5_tts.infer.utils_infer as ui
    import guards
    if getattr(ui, "_RIME_CHAR_DURATION", False):
        return "char_count (patched)"
    src = textwrap.dedent(inspect.getsource(ui.infer_batch_process))
    old = ('ref_text_len = len(ref_text.encode("utf-8"))', 'gen_text_len = len(gen_text.encode("utf-8"))')
    if not all(o in src for o in old):
        raise RuntimeError("f5_tts infer_batch_process changed; duration patch not applied")
    src = src.replace(old[0], "ref_text_len = _rime_char_count(ref_text)")
    src = src.replace(old[1], "gen_text_len = _rime_char_count(gen_text)")
    ui._rime_char_count = lambda t: max(1, guards.char_count(t))
    exec(compile(src, ui.__file__, "exec"), ui.__dict__)
    ui._RIME_CHAR_DURATION = True
    log.info("IndicF5: duration rule patched (UTF-8 bytes -> Unicode letter/digit/mark count)")
    return "char_count (patched)"


def _sf_load(path, *a, **k):
    """torchaudio.load replacement (torchaudio 2.11 needs torchcodec+ffmpeg). Same contract: (float32 [C, T], sr)."""
    import soundfile as sf
    y, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return torch.from_numpy(y.T.copy()), sr


_PYDUB_ORIG = None


def _pydub_wav_via_soundfile(cls, file, format=None, *a, **k):
    """pydub.AudioSegment.from_file for WAV via soundfile. pydub silently falls back to ffprobe (not installed) when its
    own WAV reader raises, which masked an iCloud read error as `No such file: ffprobe` (RUN_LOG.md). PCM16 samples are
    decoded identically; any real read error now surfaces as itself."""
    import io
    import soundfile as sf
    name = file if isinstance(file, (str, Path)) else None
    if (format or "").lower() == "wav" or (name and str(name).lower().endswith(".wav")):
        if isinstance(file, io.IOBase):
            file.seek(0)
        y, sr = sf.read(file if name is None else str(name), dtype="int16", always_2d=True)
        return cls(data=y.tobytes(), sample_width=2, frame_rate=sr, channels=y.shape[1])
    return _PYDUB_ORIG.__func__(cls, file, format, *a, **k)


def _patch_f5_audio_load():
    global _PYDUB_ORIG
    import f5_tts.infer.utils_infer as ui
    from pydub import AudioSegment
    ui.torchaudio.load = _sf_load
    if _PYDUB_ORIG is None:
        _PYDUB_ORIG = AudioSegment.__dict__["from_file"]
        AudioSegment.from_file = classmethod(_pydub_wav_via_soundfile)


class IndicF5Engine:
    name = "indicf5"

    def __init__(self, repo: str | None = None):
        import os
        os.environ.setdefault("WANDB_MODE", "disabled")   # f5_tts imports wandb (training code); never used here
        self.repo = repo or CFG["engines"]["indicf5"]["repo"]
        self.dev = au.device()
        t0 = time.time()
        # transformers 5 instantiates models on the meta device, but INF5Model.__init__ builds Vocos/DiT with real
        # tensors -> "Tensor on device cpu is not on the expected device meta". Build the remote class directly and
        # load model.safetensors ourselves (strict: every key must match).
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file
        from transformers import AutoConfig
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        revision = CFG["engines"]["indicf5"].get("revision")
        cfg = AutoConfig.from_pretrained(self.repo, trust_remote_code=True, revision=revision)
        cls = get_class_from_dynamic_module("model.INF5Model", self.repo, revision=revision)
        _patch_f5_audio_load()
        self.duration_rule = _patch_f5_duration() if CFG["engines"]["indicf5"].get("char_duration", True) else "utf8_bytes (upstream)"
        self.model = cls(cfg)
        sd = load_file(hf_hub_download(self.repo, "model.safetensors", revision=revision))
        res = self.model.load_state_dict(sd, strict=True)
        log.info(f"IndicF5 weights loaded strictly ({len(sd)} tensors): {res}")
        # unwrap torch.compile (identical weights/maths; compile is unreliable on MPS/CPU)
        for name in ("ema_model", "vocoder"):
            m = getattr(self.model, name)
            if hasattr(m, "_orig_mod"):
                setattr(self.model, name, m._orig_mod)
        self.model.eval()
        try:
            self.model.to(self.dev)
        except Exception as e:  # noqa
            log.warning(f"IndicF5 .to({self.dev}) failed ({e}); staying on CPU"); self.dev = "cpu"
        self.load_s = time.time() - t0
        log.info(f"IndicF5 loaded on {self.dev} in {self.load_s:.1f}s")

    def generate(self, text, ref_wav_24k: str, ref_text: str, *, seed: int, **_):
        torch.manual_seed(seed); np.random.seed(seed)
        t0 = time.time()
        with torch.no_grad():
            y = self.model(text, ref_audio_path=str(ref_wav_24k), ref_text=ref_text)
        y = np.asarray(y)
        if y.dtype == np.int16:
            y = y.astype(np.float32) / 32768.0
        return y.astype(np.float32).reshape(-1), None, {"gen_s": round(time.time() - t0, 2),
                                                        "duration_rule": self.duration_rule}

    def close(self):
        del self.model
        au.free_memory()


class EnglishF5Engine:
    """English-capable F5-TTS voice-cloning candidate engine (separate from IndicF5)."""
    name = "english_f5"

    def __init__(self):
        _patch_f5_audio_load()  # use the repository's soundfile WAV loader (avoids TorchCodec/ffmpeg dependence)
        from f5_tts.api import F5TTS
        import os
        cfg = CFG["engines"]["english_f5"]
        os.environ.setdefault("WANDB_MODE", "disabled")
        self.repo = cfg["repo"]
        self.revision = cfg["revision"]
        self.dev = au.device()
        self.sr = int(cfg.get("sample_rate", 24000))
        # F5-TTS API loads pinned weights/vocabulary from the local HF snapshot;
        # this keeps the runtime independent of the mutable model-card default.
        from huggingface_hub import snapshot_download
        snap = Path(snapshot_download(self.repo, revision=self.revision,
                                      allow_patterns=["F5TTS_v1_Base/model_1250000.safetensors",
                                                      "F5TTS_v1_Base/vocab.txt"]))
        model_dir = snap / "F5TTS_v1_Base"
        vocoder_repo = cfg["vocoder_repo"]
        vocoder_rev = cfg["vocoder_revision"]
        vocoder_dir = Path(snapshot_download(vocoder_repo, revision=vocoder_rev,
                                             allow_patterns=["config.yaml", "pytorch_model.bin"]))
        self.model = F5TTS(model="F5TTS_v1_Base",
                           ckpt_file=str(model_dir / "model_1250000.safetensors"),
                           vocab_file=str(model_dir / "vocab.txt"), vocoder_local_path=str(vocoder_dir),
                           device=self.dev)

    def generate(self, text: str, ref_wav_24k: str, ref_text: str, *, seed: int):
        t0 = time.time()
        wav, sr, _ = self.model.infer(ref_file=ref_wav_24k, ref_text=ref_text, gen_text=text,
                                      nfe_step=int(CFG["engines"]["english_f5"]["nfe_steps"]),
                                      seed=int(seed), show_info=lambda *_: None)
        y = np.asarray(wav, dtype=np.float32).reshape(-1)
        if sr != self.sr:
            y = au.resample(y, int(sr), self.sr)
        return y, None, {"gen_s": round(time.time() - t0, 2), "sample_rate": self.sr,
                         "complete_eos": True, "seed": int(seed)}

    def close(self):
        del self.model
        au.free_memory()
