"""Stage registry. Each stage loads one model, scores every clip, frees the GPU."""
from __future__ import annotations


def run_stage(name, clips, device, errors):
    from . import naturalness as N
    from . import pronunciation as P
    from . import speaker as S
    table = {
        "prosody": lambda: N.stage_prosody(clips, device, errors),
        "utmos22": lambda: N.stage_utmos22(clips, device, errors),
        "utmosv2": lambda: N.stage_utmosv2(clips, device, errors),
        "anchors": lambda: P.stage_anchors(clips, device, errors),
        "ctc_mms": lambda: P.stage_ctc(clips, device, errors, "mms"),
        "ctc_vak": lambda: P.stage_ctc(clips, device, errors, "vak"),
        "whisper": lambda: P.stage_whisper(clips, device, errors),
        "spk_wavlm": lambda: S.stage_wavlm(clips, device, errors),
        "spk_ecapa": lambda: S.stage_ecapa(clips, device, errors),
        "spk_resnet293": lambda: S.stage_wespeaker(clips, device, errors, "resnet293"),
        "spk_resnet221": lambda: S.stage_wespeaker(clips, device, errors, "resnet221"),
    }
    if name not in table:
        raise ValueError(f"unknown stage {name}")
    return table[name]()


STAGES = ["prosody", "utmos22", "utmosv2", "anchors", "ctc_mms", "ctc_vak", "whisper",
          "spk_wavlm", "spk_ecapa", "spk_resnet293", "spk_resnet221"]
