"""Shard-by-shard FP32 -> FP16 copy of a HF checkpoint (low memory). Copies config/tokenizer files unchanged."""
import json, shutil, sys
from pathlib import Path
import torch
from safetensors.torch import load_file, save_file
from huggingface_hub import snapshot_download
src = sorted((Path.home()/".cache/huggingface/hub"/("models--"+sys.argv[1].replace("/","--"))/"snapshots").iterdir())[-1]; dst = Path(sys.argv[2]); dst.mkdir(parents=True, exist_ok=True)
for f in src.iterdir():
    if f.suffix != ".safetensors" and f.is_file() and f.name != "model.safetensors.index.json":
        shutil.copy(f.resolve(), dst / f.name)
idx = json.loads((src / "model.safetensors.index.json").read_text())
total = 0
for shard in sorted(set(idx["weight_map"].values())):
    sd = load_file(str(src / shard))
    sd = {k: (v.to(torch.float16) if v.is_floating_point() else v) for k, v in sd.items()}
    total += sum(v.numel() * v.element_size() for v in sd.values())
    save_file(sd, str(dst / shard), metadata={"format": "pt"}); del sd
    print("converted", shard, flush=True)
idx["metadata"] = {"total_size": total}
(dst / "model.safetensors.index.json").write_text(json.dumps(idx, indent=2))
cfg = json.loads((dst / "config.json").read_text()); cfg["torch_dtype"] = "float16"; cfg["dtype"] = "float16"
(dst / "config.json").write_text(json.dumps(cfg, indent=2))
print("total bytes", total)
