"""LM-free character-CTC acoustic scorers.

For an utterance x and any candidate transcript y we compute the exact CTC
log-likelihood log p(y | x) (sum over all alignments).  No language model is
involved, so a mispronounced word is *not* silently corrected, which is the
failure mode of ASR round-trips the problem statement warns about.
"""
from __future__ import annotations

import unicodedata

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoProcessor, Wav2Vec2ForCTC, Wav2Vec2Processor

NEG = -1.0e4


class CTCScorer:
    def __init__(self, model_id: str, lang: str, device: str = "cuda", mms_lang: str | None = None,
                 revision: str | None = None, blank_token: str | None = None):
        self.model_id, self.lang, self.device = model_id, lang, device
        kw = {"revision": revision} if revision else {}
        if mms_lang:
            self.processor = AutoProcessor.from_pretrained(model_id, **kw)
            self.processor.tokenizer.set_target_lang(mms_lang)
            self.model = Wav2Vec2ForCTC.from_pretrained(model_id, target_lang=mms_lang,
                                                        ignore_mismatched_sizes=True, **kw)
        else:  # plain processor on purpose: no n-gram LM, LM-free scoring
            self.processor = Wav2Vec2Processor.from_pretrained(model_id, **kw)
            self.model = Wav2Vec2ForCTC.from_pretrained(model_id, **kw)
        # fp16 on GPU (as validated); fp32 on CPU
        self.dtype = torch.float16 if str(device).startswith("cuda") else torch.float32
        self.model = self.model.to(device, self.dtype).eval()
        tok = self.processor.tokenizer
        self.vocab = tok.get_vocab()
        # fairseq-converted checkpoints (vakyansh) use <s> as the CTC blank
        self.blank = self.vocab[blank_token] if blank_token else tok.pad_token_id
        self.delim = self.vocab.get(tok.word_delimiter_token, None) if hasattr(tok, "word_delimiter_token") else None
        self.id2tok = {v: k for k, v in self.vocab.items()}
        self.lower = getattr(tok, "do_lower_case", False)

    # ------------------------------------------------------------------
    @torch.inference_mode()
    def logprobs(self, wav16: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(wav16.astype(np.float32))
        x = (x - x.mean()) / (x.std() + 1e-7)
        logits = self.model(x[None].to(self.device, self.dtype)).logits[0].float()
        return F.log_softmax(logits, dim=-1)  # (T, C)

    def encode(self, text: str) -> tuple[list[int], int]:
        ids, unk = [], 0
        for w_i, word in enumerate(text.split()):
            if w_i and self.delim is not None:
                ids.append(self.delim)
            for ch in word:
                if ch in self.vocab:
                    ids.append(self.vocab[ch])
                    continue
                dec = unicodedata.normalize("NFD", ch)
                if all(c in self.vocab for c in dec):
                    ids.extend(self.vocab[c] for c in dec)
                else:
                    unk += 1
        return ids, unk

    def loglik(self, lp: torch.Tensor, texts: list[str]) -> np.ndarray:
        """Exact CTC log p(y|x) for each text (batched over texts)."""
        encs = [self.encode(t)[0] for t in texts]
        out = np.full(len(texts), NEG, dtype=np.float64)
        valid = [i for i, e in enumerate(encs) if 0 < len(e) <= lp.shape[0]]
        if not valid:
            return out
        T, C = lp.shape
        B = len(valid)
        tgt = torch.tensor([t for i in valid for t in encs[i]], dtype=torch.long)
        tl = torch.tensor([len(encs[i]) for i in valid], dtype=torch.long)
        il = torch.full((B,), T, dtype=torch.long)
        lpb = lp.unsqueeze(1).expand(T, B, C).contiguous().cpu()
        loss = F.ctc_loss(lpb, tgt, il, tl, blank=self.blank, reduction="none", zero_infinity=False)
        ll = (-loss).double().numpy()
        ll[~np.isfinite(ll)] = NEG
        out[valid] = ll
        return out

    def greedy(self, lp: torch.Tensor) -> str:
        best = lp.argmax(-1).tolist()
        toks, prev = [], None
        for b in best:
            if b != prev and b != self.blank:
                toks.append(b)
            prev = b
        s = []
        for t in toks:
            tok = self.id2tok.get(t, "")
            if t == self.delim:
                s.append(" ")
            elif len(tok) == 1 or not tok.startswith("<"):
                s.append(tok)
        return unicodedata.normalize("NFC", "".join(s)).strip()

    @staticmethod
    def best_path(lp: torch.Tensor) -> float:
        return float(lp.max(-1).values.sum())
