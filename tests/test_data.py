from __future__ import annotations

import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def rows(path: Path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


class DataTests(unittest.TestCase):
    def test_annotation_panels(self) -> None:
        expected = {
            "m2sag_train_role_candidates.jsonl": 494,
            "m2sag_test_role_candidates.jsonl": 495,
        }
        for name, count in expected.items():
            records = rows(ROOT / "data" / "annotations" / name)
            self.assertEqual(len(records), count)
            for record in records:
                self.assertGreaterEqual(len(record["candidates"]), 2)
                self.assertEqual(
                    sum(bool(item["is_gold"]) for item in record["candidates"]),
                    1,
                )

    def test_projection_counts_and_anonymity(self) -> None:
        expected = {
            "role_initialization.jsonl": 328,
            "stability.jsonl": 164,
            "role_coverage.jsonl": 809,
        }
        forbidden = ("/home/", "/Users/", "/workspace/private", '"image": "/')
        for name, count in expected.items():
            path = ROOT / "data" / "projections" / name
            records = rows(path)
            self.assertEqual(len(records), count)
            text = path.read_text(encoding="utf-8")
            self.assertFalse(any(item in text for item in forbidden))
            self.assertTrue(
                all(
                    {"id", "image_id", "input", "output", "metadata"}
                    <= set(record)
                    for record in records
                )
            )


if __name__ == "__main__":
    unittest.main()
