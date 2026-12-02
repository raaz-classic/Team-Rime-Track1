from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from appendix_a import sha256_uint  # noqa: E402


def load_script(name: str, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, SCRIPTS_DIR / name)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load {name}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


selector = load_script("03_select_eval_items.py", "select_eval_items")
bootstrap = load_script("05_bootstrap_score.py", "bootstrap_score")


class AppendixAInputTests(unittest.TestCase):
    def test_pooled_sentence_ids_and_language_filter(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "sentences.csv"
            path.write_text(
                "team_id,sentence_id,language,text\n"
                "3962,mai_001,Maithili,own sentence\n"
                "1200,mai_001,mai,pooled sentence\n"
                "1200,hin_001,Hindi,hindi sentence\n",
                encoding="utf-8",
            )

            items = selector.load_candidates(
                path,
                value_column="text",
                id_columns=("item_id", "sentence_id"),
                language="Maithili",
            )

        eligible = [
            item_id for item_id, row in items.items()
            if not selector.is_own_team(item_id, row, "3962")
        ]
        self.assertEqual(eligible, ["1200/mai_001"])
        self.assertEqual(items["1200/mai_001"]["text"], "pooled sentence")

    def test_duplicate_pooled_ids_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "sentences.csv"
            path.write_text(
                "team_id,item_id,text\n1200,mai_001,first\n1200,mai_001,second\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "duplicate pooled ID"):
                selector.load_candidates(
                    path,
                    value_column="text",
                    id_columns=("item_id", "sentence_id"),
                )

    def test_speaker_csv_resolves_relative_audio_path(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "spk.wav").write_bytes(b"wav")
            pool = root / "speakers.csv"
            pool.write_text(
                "team_id,speaker_id,audio_path\n1200,spk9,spk.wav\n",
                encoding="utf-8",
            )

            items = selector.load_speaker_candidates(pool)

        self.assertEqual(items["1200/spk9"]["audio_path"], str((root / "spk.wav").resolve()))

    def test_selection_cli_writes_canonical_ids_and_excludes_own_team(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "own.wav").write_bytes(b"wav")
            (root / "pooled.wav").write_bytes(b"wav")
            sentence_pool = root / "sentences.csv"
            sentence_pool.write_text(
                "team_id,sentence_id,language,text\n"
                "3962,mai_own,Maithili,own sentence\n"
                "1200,mai_001,Maithili,pooled sentence\n",
                encoding="utf-8",
            )
            speaker_pool = root / "speakers.csv"
            speaker_pool.write_text(
                "team_id,speaker_id,audio_path\n"
                "3962,spk_own,own.wav\n"
                "1200,spk9,pooled.wav\n",
                encoding="utf-8",
            )
            output_dir = root / "selection"
            with patch(
                "sys.argv",
                [
                    "03_select_eval_items.py",
                    "--seed", "123",
                    "--sentences-pool", str(sentence_pool),
                    "--speakers-pool", str(speaker_pool),
                    "--num-sentences", "1",
                    "--output-dir", str(output_dir),
                ],
            ):
                selector.main()

            manifest = json.loads((output_dir / "selected_items.json").read_text())

        self.assertEqual(len(manifest["selected_sentences"]), 1)
        self.assertEqual(manifest["selected_sentences"][0]["item_id"], "1200/mai_001")
        self.assertEqual(manifest["selected_speaker"]["item_id"], "1200/spk9")

    def test_official_bootstrap_vector_and_selection_score_match(self) -> None:
        self.assertEqual(
            [
                sha256_uint(f"123|bootstrap|facts_and_names|1|{j}") % 10
                for j in range(3)
            ],
            [0, 8, 1],
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            manifest_path = Path(temp_dir) / "selected_items.json"
            manifest_path.write_text(
                json.dumps({
                    "seed": 123,
                    "selected_sentences": [{"item_id": "1200/mai_001"}],
                }),
                encoding="utf-8",
            )
            bootstrap.validate_scores_match_selection(
                {"1200/mai_001": 0.6}, manifest_path, 123
            )
            with self.assertRaisesRegex(ValueError, "does not match"):
                bootstrap.validate_scores_match_selection(
                    {"1200/mai_002": 0.6}, manifest_path, 123
                )


if __name__ == "__main__":
    unittest.main()
