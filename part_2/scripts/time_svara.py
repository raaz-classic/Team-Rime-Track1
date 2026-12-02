"""Feasibility probe: load base Svara in FP16 on MPS and time one voice-clone generation."""
import time, gc, sys, json, os
import numpy as np, soundfile as sf, torch, librosa, psutil
from transformers import AutoModelForCausalLM, AutoTokenizer
from snac import SNAC
dev = "mps" if torch.backends.mps.is_available() else "cpu"
repo = sys.argv[1] if len(sys.argv) > 1 else "kenpath/svara-tts-v1"
t0 = time.time()
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.float16, low_cpu_mem_usage=True).to(dev).eval()
t_load = time.time() - t0
print(f"loaded {repo} in {t_load:.1f}s; rss={psutil.Process().memory_info().rss/1e9:.2f}GB "
      f"mps_alloc={torch.mps.current_allocated_memory()/1e9 if dev=='mps' else 0:.2f}GB", flush=True)
snac = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").to(dev).eval()
y, sr = sf.read("spk2_en.wav", dtype="float32"); y = librosa.resample(y, orig_sr=sr, target_sr=24000)[: 24000 * 6]
with torch.no_grad():
    codes = snac.encode(torch.from_numpy(y).to(dev).view(1, 1, -1))
off = [128266 + i * 4096 for i in range(7)]; ref = []
for i in range(codes[0].shape[1]):
    ref += [int(codes[0][0][i]) + off[0], int(codes[1][0][2*i]) + off[1], int(codes[2][0][4*i]) + off[2],
            int(codes[2][0][4*i+1]) + off[3], int(codes[1][0][2*i+1]) + off[4], int(codes[2][0][4*i+2]) + off[5],
            int(codes[2][0][4*i+3]) + off[6]]
text = "Hello, your one time password is four eight two nine one zero."
T = lambda s: tok(s, return_tensors="pt", add_special_tokens=False).input_ids
ids = torch.cat([torch.tensor([[128000]]),
                 torch.tensor([[128261, 128257]]), torch.tensor([ref]), torch.tensor([[128258, 128262, 128009]]),
                 torch.tensor([[128259, 156939]]), T(text), torch.tensor([[128260, 128009, 128261, 128257]])], 1).to(dev)
print("prompt tokens:", ids.shape[1], flush=True)
t0 = time.time()
with torch.no_grad():
    out = model.generate(input_ids=ids, max_new_tokens=420, do_sample=True, temperature=0.7, top_p=0.95,
                         repetition_penalty=1.1, eos_token_id=128258)
dt = time.time() - t0; n_new = out.shape[1] - ids.shape[1]
res = {"repo": repo, "device": dev, "dtype": "float16", "load_s": round(t_load, 1), "prompt_tokens": ids.shape[1],
       "new_tokens": int(n_new), "gen_s": round(dt, 1), "tok_per_s": round(n_new / dt, 2),
       "audio_s_generated": round(n_new / 7 / (24000 / 2048), 2),
       "rss_gb": round(psutil.Process().memory_info().rss / 1e9, 2),
       "mps_driver_gb": round(torch.mps.driver_allocated_memory() / 1e9, 2) if dev == "mps" else None}
print(json.dumps(res, indent=1))
json.dump(res, open("rime_tts/outputs/reports/svara_timing.json", "w"), indent=1)
