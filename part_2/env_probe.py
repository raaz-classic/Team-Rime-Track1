"""Step 0 environment probe. Never prints or stores the HF token."""
import json, os, platform, shutil, socket, sys, time
from pathlib import Path

def probe():
    info = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "python": sys.version.split()[0], "os": platform.platform(),
            "machine": platform.machine(), "cpu_count": os.cpu_count()}
    try:
        import psutil
        info["ram_gb"] = round(psutil.virtual_memory().total / 1e9, 2)
        info["ram_available_gb"] = round(psutil.virtual_memory().available / 1e9, 2)
    except Exception as e:
        info["ram_gb"] = f"unknown ({e})"
    du = shutil.disk_usage(Path(__file__).resolve().parent)
    info["disk_free_gb"] = round(du.free / 1e9, 2)
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda_available"] = torch.cuda.is_available()
        info["cuda_vram_gb"] = (round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)
                                if torch.cuda.is_available() else None)
        info["mps_available"] = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    except Exception as e:
        info["torch"] = f"not importable ({e})"
        info["cuda_available"] = False; info["mps_available"] = False; info["cuda_vram_gb"] = None
    try:
        socket.create_connection(("huggingface.co", 443), timeout=8).close()
        info["internet_hf"] = True
    except Exception:
        info["internet_hf"] = False
    hf = {"env_HF_TOKEN_set": bool(os.environ.get("HF_TOKEN"))}
    try:
        from huggingface_hub import whoami
        w = whoami()
        hf.update(logged_in=True, user=w.get("name"))
    except Exception as e:
        hf.update(logged_in=False, reason=type(e).__name__)
    info["hf"] = hf
    info["ffmpeg"] = shutil.which("ffmpeg")
    # mode selection
    if info["cuda_available"] and (info["cuda_vram_gb"] or 0) >= 12 and info["internet_hf"] and hf["logged_in"]:
        mode = "FULL"
    elif info["internet_hf"]:
        mode = "LITE"
    else:
        mode = "OFFLINE"
    info["execution_mode"] = mode
    return info

if __name__ == "__main__":
    info = probe()
    out = Path(__file__).resolve().parent / "outputs" / "reports" / "env.json"
    out.write_text(json.dumps(info, indent=2))
    w = max(len(k) for k in info)
    for k, v in info.items():
        print(f"{k:<{w}} : {v}")
    print(f"\nsaved -> {out}")
