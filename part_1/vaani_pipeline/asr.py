"""ASR transcription with per-token confidence."""

from __future__ import annotations

import numpy as np

from . import config


def transcribe_with_token_confidence(asr, audio_path):
    """Transcribe one clip in native mode and score it.

    Decoding is greedy with the model's native-mode prompt (ITN on, not
    romanized). The confidence is the mean softmax probability of each
    generated token.

    Returns ``{"transcript", "mean_token_confidence", "token_count"}``.
    """
    import torch

    wav = asr._load(audio_path)
    feats, mask = asr._features(wav)

    # Native mode: ITN enabled, not romanized
    prompt = asr.tokenizer.encode_prompt(
        config.ASR_LANGUAGE,
        itn=config.ASR_ITN,
        romanized=config.ASR_ROMANIZED,
    )

    decoder_ids = torch.tensor(
        [prompt],
        device=asr.device,
    )

    with torch.inference_mode():
        output = asr.model.generate(
            input_features=feats,
            attention_mask=mask,
            decoder_input_ids=decoder_ids,
            max_new_tokens=config.MAX_NEW_TOKENS,
            return_dict_in_generate=True,
            output_scores=True,
        )

    generated_sequence = output.sequences[0]
    prompt_length = len(prompt)

    token_probabilities = []

    for step, logits in enumerate(output.scores):
        token_position = prompt_length + step

        if token_position >= len(generated_sequence):
            break

        token_id = generated_sequence[token_position].item()

        probabilities = torch.softmax(
            logits[0].float(),
            dim=-1,
        )

        token_probability = probabilities[token_id].item()
        token_probabilities.append(token_probability)

    transcript_ids = asr.tokenizer.strip_prompt_and_trim(
        generated_sequence.tolist(),
        prompt,
    )

    transcript = asr.tokenizer.decode(transcript_ids).strip()

    mean_token_confidence = (
        float(np.mean(token_probabilities))
        if token_probabilities else 0.0
    )

    return {
        "transcript": transcript,
        "mean_token_confidence": mean_token_confidence,
        "token_count": len(token_probabilities),
    }
