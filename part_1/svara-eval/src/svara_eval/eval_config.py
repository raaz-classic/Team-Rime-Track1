"""Central path configuration for svara-eval.

Every external path is resolved here: an environment variable wins, otherwise
the default inside this repository is used. Standard library only, because this
module is imported from all three environments (tts, asr, indic_tn).

Environment variables (see .env.example):
    SVARA_TN_PYTHON    Python of the indic_tn env
    SVARA_ASR_PYTHON   Python of the IndicConformer env
    SVARA_TN_ENV       conda env name to look up when SVARA_TN_PYTHON is unset
    SVARA_ASR_ENV      conda env name to look up when SVARA_ASR_PYTHON is unset
    INDICLID_DIR       IndicLID Inference directory (contains ai4bharat/ and models/)
    INDIC_TN_REPO      indic-text-normalization checkout
    SVARA_ASR_SCRIPT   IndicConformer inference script
    SVARA_ASR_MODEL    IndicConformer .nemo checkpoint
    SVARA_HF_UNPINNED  set to 1 to load Hugging Face models at their latest
                       revision instead of the commits pinned in HF_REVISIONS
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src" / "svara_eval"
THIRD_PARTY_DIR = REPO_ROOT / "third_party"
MODELS_DIR = REPO_ROOT / "models"

# Env names created from envs/*.yml first, then the names used on the original machine.
DEFAULT_TN_ENV_NAMES = ("indic_tn",)
DEFAULT_ASR_ENV_NAMES = ("asr_indicconformer", "indicconformer")


def _conda_env_roots() -> list[Path]:
    roots: list[Path] = []
    for variable in ("CONDA_EXE", "MAMBA_EXE"):
        executable = os.environ.get(variable)
        if executable:
            roots.append(Path(executable).resolve().parents[1] / "envs")
    for variable in ("MAMBA_ROOT_PREFIX", "CONDA_ROOT"):
        prefix = os.environ.get(variable)
        if prefix:
            roots.append(Path(prefix) / "envs")
    prefix = os.environ.get("CONDA_PREFIX")
    if prefix:
        prefix_path = Path(prefix)
        # Inside an env, CONDA_PREFIX is <base>/envs/<name>; at base it is <base>.
        roots.append(prefix_path.parent if prefix_path.parent.name == "envs" else prefix_path / "envs")
    roots += [Path.home() / name / "envs" for name in ("miniconda3", "anaconda3", "miniforge3", "mambaforge")]
    unique: list[Path] = []
    for root in roots:
        if root not in unique:
            unique.append(root)
    return unique


def resolve_env_python(variable: str, env_variable: str, default_names: tuple[str, ...]) -> str:
    """Return the Python executable of a conda env.

    Order: explicit $variable, then env named by $env_variable, then default names.
    If nothing exists, returns the first candidate path so error messages show
    where it was expected.
    """
    explicit = os.environ.get(variable)
    if explicit:
        return explicit
    names = (os.environ[env_variable],) if os.environ.get(env_variable) else default_names
    candidates = [root / name / "bin" / "python" for name in names for root in _conda_env_roots()]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return str(candidates[0]) if candidates else f"<{variable} not set>"


def _path(variable: str, default: Path) -> str:
    return str(Path(os.environ.get(variable, default)).expanduser().resolve())


TN_PYTHON = resolve_env_python("SVARA_TN_PYTHON", "SVARA_TN_ENV", DEFAULT_TN_ENV_NAMES)
ASR_PYTHON = resolve_env_python("SVARA_ASR_PYTHON", "SVARA_ASR_ENV", DEFAULT_ASR_ENV_NAMES)
INDICLID_DIR = _path("INDICLID_DIR", THIRD_PARTY_DIR / "IndicLID" / "Inference")
INDIC_TN_REPO = _path("INDIC_TN_REPO", THIRD_PARTY_DIR / "indic-text-normalization")
TN_SCRIPT = str(SRC_DIR / "indic_tn_normalizer.py")
ASR_SCRIPT = _path("SVARA_ASR_SCRIPT", SRC_DIR / "asr" / "inference_maithili.py")
ASR_MODEL = _path("SVARA_ASR_MODEL", MODELS_DIR / "indicconformer_stt_mai_hybrid_rnnt_large.nemo")


# Hugging Face models are loaded at these exact commits (see models.freeze.txt).
HF_REVISIONS = {
    "kenpath/svara-tts-v1": "db8a02fc1e4eab827ff6dda5bed3b56d4d2dd51e",
    "hubertsiuzdak/snac_24khz": "d73ad176a12188fcf4f360ba3bf2c2fbbe8f58ec",
    "openai/whisper-large-v3": "06f233fe06e710322aca913c1bc4249a0d71fce1",
    "microsoft/wavlm-base-plus-sv": "feb593a6c23c1cc3d9510425c29b0a14d2b07b1e",
    "ai4bharat/IndicBERTv2-MLM-only": "8598f13fe52443bc3fc054fcd665944560145b5c",
}


def hf_revision(model_name: str | Path) -> str | None:
    """Pinned commit for a Hugging Face repo id; None for local paths or unknown repos."""
    if os.environ.get("SVARA_HF_UNPINNED") == "1":
        return None
    return HF_REVISIONS.get(str(model_name))
