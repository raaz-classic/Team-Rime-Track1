"""Every public model the two evaluators use, pinned to an exact revision.

Nothing is trained here: both evaluators only run public checkpoints.
"""

REVISIONS = {
    "facebook/mms-1b-all": "3d33597edbdaaba14a8e858e2c8caa76e3cec0cd",
    "Harveenchadha/vakyansh-wav2vec2-hindi-him-4200": "e2568c3f7868d8aa3aaabcf28fa100d10d54c170",
    "Harveenchadha/vakyansh-wav2vec2-tamil-tam-250": "0bd7c7d87da18a71b246ce3e543244bdba983e36",
    "openai/whisper-large-v3": "06f233fe06e710322aca913c1bc4249a0d71fce1",
    "microsoft/wavlm-base-plus-sv": "feb593a6c23c1cc3d9510425c29b0a14d2b07b1e",
    "speechbrain/spkrec-ecapa-voxceleb": "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286",
    "Wespeaker/wespeaker-voxceleb-resnet293-LM": "6e6bffe5bf3d772a1f143dc6dbfea58a0799ea83",
    "Wespeaker/wespeaker-voxceleb-resnet221-LM": "26732f43821f238bfb258c5ef54924a798e62118",
    "sarulab-speech/UTMOSv2": "506474f2b33dc77c234d668cc419be1861899cad",
    "facebook/mms-tts-hin": "1d83b223ec78e30b944f7d96bd117eb3d7023303",
    "facebook/mms-tts-tam": "e9cf59dae34f0f51e3b1842876a658e4516f9fe4",
}

# Loaded inside the utmosv2 package (its SSL and spectrogram branches). utmosv2 does not take a
# revision argument, so these are recorded and hashed in freeze.txt rather than passed in.
INDIRECT_REVISIONS = {
    "facebook/wav2vec2-base": "0b5b8e868dd84f03fd87d01f9c4ff0f080fecfe8",
    "timm/tf_efficientnetv2_s.in21k_ft_in1k": "ea9abc143ea2b9d8e1ec1de277bce02149b9cf0e",
}

# UTMOS22 "strong" (SpeechMOS) is served through torch.hub at a fixed tag.
UTMOS22_HUB = ("tarepan/SpeechMOS:v1.2.0", "utmos22_strong")

MMS_ASR = "facebook/mms-1b-all"
MMS_ADAPTER = {"hi": "hin", "ta": "tam"}
VAKYANSH = {"hi": "Harveenchadha/vakyansh-wav2vec2-hindi-him-4200",
            "ta": "Harveenchadha/vakyansh-wav2vec2-tamil-tam-250"}
WHISPER = "openai/whisper-large-v3"
WAVLM_SV = "microsoft/wavlm-base-plus-sv"
ECAPA = "speechbrain/spkrec-ecapa-voxceleb"
WESPEAKER = {"resnet293": ("Wespeaker/wespeaker-voxceleb-resnet293-LM", "voxceleb_resnet293_LM.onnx"),
             "resnet221": ("Wespeaker/wespeaker-voxceleb-resnet221-LM", "voxceleb_resnet221_LM.onnx")}
MMS_TTS = {"hi": "facebook/mms-tts-hin", "ta": "facebook/mms-tts-tam"}
UTMOSV2 = "sarulab-speech/UTMOSv2"  # fold checkpoints fold{0..4}_s42_best_model.pth


def rev(repo: str):
    return REVISIONS.get(repo)


# Every model Part 4 loads: who publishes it, what it is, and what it is used for.
# (Revisions above; file formats and SHA-256 hashes are read from the files by scripts/make_freeze.py.)
MODEL_CARDS = [
    {"repo": "facebook/mms-1b-all", "owner": "Meta AI", "source": "huggingface",
     "architecture": "wav2vec 2.0 CTC (MMS-1B) with per-language adapters; adapters used: hin, tam",
     "used_by": ["indicjudge"], "role": "pronunciation: LM-free CTC phonological probing and CER; minimal-pair margin"},
    {"repo": "Harveenchadha/vakyansh-wav2vec2-hindi-him-4200", "owner": "Vakyansh (Harveen Chadha)", "source": "huggingface",
     "architecture": "wav2vec 2.0 CTC, Hindi", "used_by": ["indicjudge"],
     "role": "pronunciation (Hindi): CTC probing and CER; minimal-pair margin"},
    {"repo": "Harveenchadha/vakyansh-wav2vec2-tamil-tam-250", "owner": "Vakyansh (Harveen Chadha)", "source": "huggingface",
     "architecture": "wav2vec 2.0 CTC, Tamil", "used_by": ["indicjudge"],
     "role": "pronunciation (Tamil): CTC probing and CER; minimal-pair margin"},
    {"repo": "openai/whisper-large-v3", "owner": "OpenAI", "source": "huggingface",
     "architecture": "Whisper encoder-decoder (large-v3)", "used_by": ["baseline", "indicjudge"],
     "role": "PS fixed CER tool; transcription (greedy) and teacher-forced sentence likelihood for predicted_word"},
    {"repo": "microsoft/wavlm-base-plus-sv", "owner": "Microsoft", "source": "huggingface",
     "architecture": "WavLM Base+ with x-vector head", "used_by": ["baseline", "indicjudge"],
     "role": "PS fixed speaker-similarity tool: cosine of x-vectors"},
    {"repo": "speechbrain/spkrec-ecapa-voxceleb", "owner": "SpeechBrain", "source": "huggingface",
     "architecture": "ECAPA-TDNN speaker embedding (VoxCeleb)", "used_by": ["indicjudge"], "role": "speaker similarity"},
    {"repo": "Wespeaker/wespeaker-voxceleb-resnet293-LM", "owner": "WeSpeaker", "source": "huggingface",
     "architecture": "ResNet-293 speaker embedding, ONNX", "used_by": ["indicjudge"], "role": "speaker similarity"},
    {"repo": "Wespeaker/wespeaker-voxceleb-resnet221-LM", "owner": "WeSpeaker", "source": "huggingface",
     "architecture": "ResNet-221 speaker embedding, ONNX", "used_by": ["indicjudge"], "role": "speaker similarity"},
    {"repo": "sarulab-speech/UTMOSv2", "owner": "SaruLab", "source": "huggingface",
     "architecture": "UTMOSv2 fusion (wav2vec 2.0 SSL + EfficientNetV2 spectrogram branch), 5 folds",
     "used_by": ["indicjudge"], "role": "naturalness: predicted MOS"},
    {"repo": "facebook/wav2vec2-base", "owner": "Meta AI", "source": "huggingface",
     "architecture": "wav2vec 2.0 Base", "used_by": ["indicjudge"],
     "role": "inside UTMOSv2: feature-extractor config and initial weights (weights overwritten by the UTMOSv2 checkpoint)"},
    {"repo": "timm/tf_efficientnetv2_s.in21k_ft_in1k", "owner": "timm", "source": "huggingface",
     "architecture": "EfficientNetV2-S", "used_by": ["indicjudge"],
     "role": "inside UTMOSv2: initial weights, overwritten by the UTMOSv2 checkpoint (downloaded by timm at its default revision)"},
    {"repo": "facebook/mms-tts-hin", "owner": "Meta AI", "source": "huggingface", "architecture": "VITS TTS, Hindi",
     "used_by": ["indicjudge"], "role": "minimal-pair calibration anchors (renders of both words); examples/ generation"},
    {"repo": "facebook/mms-tts-tam", "owner": "Meta AI", "source": "huggingface", "architecture": "VITS TTS, Tamil",
     "used_by": ["indicjudge"], "role": "minimal-pair calibration anchors (renders of both words); examples/ generation"},
    {"repo": "tarepan/SpeechMOS", "owner": "tarepan", "source": "github (torch.hub)", "revision": "v1.2.0",
     "architecture": "UTMOS22 strong learner (SSL + MOS head)", "used_by": ["baseline"],
     "role": "naturalness: predicted MOS (checkpoint utmos22_strong_step7459_v1.pt from the v1.2.0 release)"},
]
