# Third-party notices

This package contains or downloads the following third-party work.

| Component | Source | Licence | How it is used |
|---|---|---|---|
| `tagger_model_round002/` (our trained word tagger) | Fine-tuned from `PhysicsWallahAI/muril-hinglish-lid`, commit `78c7329b9e6b713a6399d05e9cf13d7cff9c7a82` (itself built on Google's MuRIL) | Apache-2.0 (base model) | **Modified**: the classification head was replaced (3 labels) and all weights were fine-tuned on our data. Included in this package |
| `tagger_model_round002/vocab.txt`, `tokenizer.json` | MuRIL tokenizer, via the base model | Apache-2.0 | Included unchanged |
| `charsiu/g2p_multilingual_byT5_tiny_16_layers_100` | Hugging Face | see its model card | Downloaded at run time (English G2P) |
| `google/byt5-small` | Hugging Face | Apache-2.0 | Downloaded at run time (tokenizer only) |
| IndicXlit (`ai4bharat-transliteration`) | AI4Bharat | MIT | Installed by pip; models downloaded at run time |
| `Qwen/Qwen2.5-7B-Instruct` | Hugging Face | Apache-2.0 | Optional comparison only (`--mode lid_qwen`) |
| `mistralai/Mistral-Small-24B-Instruct-2501` | Hugging Face | Apache-2.0 | Generated the training sentences; not used at run time |
| `sarvamai/sarvam-m` | Hugging Face | Apache-2.0 | Part 3 baseline (Appendix C); not used by our system |

The Apache-2.0 licence text is at https://www.apache.org/licenses/LICENSE-2.0.

The licence for the team's own code in this repository is chosen by the team; add a `LICENSE` file for it.
