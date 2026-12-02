"""Whisper-large-v3 (the PS's fixed CER tool): free transcription with the
language set to the clip's language, and teacher-forced scoring of candidate
texts. score(y|audio) - lambda * score(y|silence) removes the decoder's
word-frequency prior, so a frequent word (pal) does not win only because it
is frequent.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from .settings import WHISPER_GENERATION, WHISPER_SCORING_BATCH

WHISPER_LANG = {"hi": "hindi", "ta": "tamil"}


class WhisperScorer:
    def __init__(self, model_id: str = "openai/whisper-large-v3", device: str = "cuda", revision: str | None = None):
        kw = {"revision": revision} if revision else {}
        self.proc = WhisperProcessor.from_pretrained(model_id, **kw)
        # fp16 on GPU (as validated); fp32 on CPU, where fp16 matmuls are slow or unsupported
        self.dtype = torch.float16 if str(device).startswith("cuda") else torch.float32
        self.model = WhisperForConditionalGeneration.from_pretrained(model_id, torch_dtype=self.dtype, **kw)
        self.model = self.model.to(device).eval()
        self.device = device
        self.tok = self.proc.tokenizer
        self._null = {}

    def _feats(self, wav16: np.ndarray) -> torch.Tensor:
        f = self.proc.feature_extractor(wav16, sampling_rate=16000, return_tensors="pt").input_features
        return f.to(self.device, self.dtype)

    @torch.inference_mode()
    def encode(self, wav16: np.ndarray):
        return self.model.model.encoder(self._feats(wav16)).last_hidden_state

    @torch.inference_mode()
    def transcribe(self, wav16: np.ndarray, lang: str) -> str:
        out = self.model.generate(self._feats(wav16), language=WHISPER_LANG[lang], task="transcribe",
                                  **WHISPER_GENERATION)
        return self.tok.batch_decode(out, skip_special_tokens=True)[0].strip()

    def _prefix(self, lang: str) -> list[int]:
        t = self.tok
        return [t.convert_tokens_to_ids(x) for x in
                ("<|startoftranscript|>", f"<|{lang}|>", "<|transcribe|>", "<|notimestamps|>")]

    @torch.inference_mode()
    def text_logprob(self, enc: torch.Tensor, texts: list[str], lang: str) -> np.ndarray:
        """Sum log p(text tokens + EOT | audio) for each text."""
        pre = self._prefix(lang)
        eot = self.tok.eos_token_id
        seqs = [pre + self.tok.encode(" " + t, add_special_tokens=False) + [eot] for t in texts]
        L = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), L), eot, dtype=torch.long)
        mask = torch.zeros((len(seqs), L), dtype=torch.bool)
        for i, s in enumerate(seqs):
            ids[i, : len(s)] = torch.tensor(s)
            mask[i, len(pre): len(s)] = True
        ids, mask = ids.to(self.device), mask.to(self.device)
        out = []
        for b in range(0, len(seqs), WHISPER_SCORING_BATCH):
            sl = slice(b, b + WHISPER_SCORING_BATCH)
            e = enc.expand(ids[sl].shape[0], -1, -1)
            logits = self.model(encoder_outputs=(e,), decoder_input_ids=ids[sl][:, :-1]).logits.float()
            lp = F.log_softmax(logits, -1)
            tgt = ids[sl][:, 1:]
            tok_lp = lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            m = mask[sl][:, 1:]
            out.append((tok_lp * m).sum(-1).cpu().double().numpy())
        return np.concatenate(out)

    def null_encoding(self):
        if "null" not in self._null:
            self._null["null"] = self.encode(np.zeros(16000, dtype=np.float32))
        return self._null["null"]
