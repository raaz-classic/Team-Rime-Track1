"""Part 3 baseline: sarvam-m rewrites each reply with the Appendix C prompt (frozen settings).

Usage (after selection):
  python baseline_sarvam_m.py --replies selected_replies.csv --out baseline_out
  python baseline_sarvam_m.py --replies selected_replies.csv --out smoke --limit 2      # quick test

--replies : CSV with columns reply_id, text (the raw selected replies)
--out     : folder. Writes <reply_id>.txt per reply and baseline_outputs.json ({reply_id: text}),
            which synthesize_part3.py reads directly, plus baseline_manifest.json.

Frozen settings (Appendix C): sarvam-m at revision 01534a53c46f2788e392dbb3d994e0fa8f04d3fd (model and
tokenizer), 4-bit NF4, the model's own chat template unchanged, the prompt as the only user message, no system
message, thinking off, greedy decoding (one beam, no repetition penalty), at most 1,024 new tokens, special
tokens removed, newly generated text only. The prompt is read from baseline/appendix_c_prompt.txt and its
SHA-256 is checked, so the frozen prompt cannot drift.
"""
import argparse
import csv
import hashlib
import json
import os
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = "sarvamai/sarvam-m"
REVISION = "01534a53c46f2788e392dbb3d994e0fa8f04d3fd"
PROMPT_FILE = os.path.join(HERE, "baseline", "appendix_c_prompt.txt")


def load_prompt():
    raw = open(PROMPT_FILE, "rb").read()
    text = raw.decode("utf-8").replace("\r\n", "\n")
    assert "{reply}" in text and "meeting-ல" in text, "appendix_c_prompt.txt is not the Appendix C prompt"
    return text, hashlib.sha256(raw).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replies", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None, help="only the first N replies (smoke test)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    prompt, prompt_sha = load_prompt()

    if not torch.cuda.is_available():
        ap.error("The official 4-bit baseline requires a CUDA GPU.")

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(
        MODEL, revision=REVISION, fix_mistral_regex=True
    )
    compute_dtype = (
        torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    )
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, quantization_config=quant_config,
        device_map="auto", torch_dtype="auto",
    )
    model.eval()
    load_s = round(time.time() - t0, 1)

    with open(a.replies, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if a.limit:
        rows = rows[:a.limit]

    outputs, timings = {}, {}
    for r in rows:
        s = time.time()
        messages = [{"role": "user", "content": prompt.replace("{reply}", r["text"])}]  # only message, no system
        inputs = tok.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=True,
            return_tensors="pt",
        ).to(model.device)
        with torch.inference_mode():
            out = model.generate(
                **inputs,
                do_sample=False,
                num_beams=1,
                repetition_penalty=1.0,
                max_new_tokens=1024,
                use_cache=True,
            )
        new_tokens = out[0, inputs["input_ids"].shape[-1]:]
        # Appendix C requires the decoded completion to reach the voice system unchanged.
        new_text = tok.decode(new_tokens, skip_special_tokens=True)
        outputs[r["reply_id"]] = new_text
        timings[r["reply_id"]] = round(time.time() - s, 2)
        with open(os.path.join(a.out, f"{r['reply_id']}.txt"), "w", encoding="utf-8", newline="\n") as f:
            f.write(new_text + "\n")
        print(r["reply_id"], "->", new_text, flush=True)

    with open(os.path.join(a.out, "baseline_outputs.json"), "w", encoding="utf-8") as f:
        json.dump(outputs, f, ensure_ascii=False, indent=2)
    manifest = {
                "model": MODEL,
                "revision": REVISION,
                "precision": "4-bit NF4 with double quantization",
                "compute_dtype": str(compute_dtype),
                "tokenizer": {"revision": REVISION, "fix_mistral_regex": True},
                "decoding": {
                    "do_sample": False, "num_beams": 1, "repetition_penalty": 1.0,
                    "max_new_tokens": 1024, "enable_thinking": False,
                    "skip_special_tokens": True, "postprocessing": "none",
                },
                "prompt_file": "baseline/appendix_c_prompt.txt", "prompt_sha256": prompt_sha,
                "replies_sha256": hashlib.sha256(open(a.replies, "rb").read()).hexdigest(),
                "n": len(outputs), "model_load_seconds": load_s, "seconds_per_reply": timings,
                "torch": torch.__version__,
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    import transformers
    manifest["transformers"] = transformers.__version__
    with open(os.path.join(a.out, "baseline_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"wrote {len(outputs)} baseline outputs to {a.out}")


if __name__ == "__main__":
    main()
