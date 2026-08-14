from __future__ import annotations

import unittest
import json
from tempfile import TemporaryDirectory
from pathlib import Path

from birdlord.context import ContextBuilder, append_context_log
from birdlord.retrieval import BirdRetriever, build_chunks
from test_retrieval import RECORDS


class ContextBuilderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.builder = ContextBuilder(BirdRetriever.build(build_chunks(RECORDS)))

    def test_identifies_species_and_chinese_field(self):
        analysis = self.builder.analyse_query("Avis silva 的栖息地是什么？")
        self.assertEqual(analysis.scientific_name, "Avis silva")
        self.assertEqual(analysis.field, "habitat")

    def test_filters_to_requested_species_and_field(self):
        bundle = self.builder.build("Where is Avis silva distributed?")
        self.assertTrue(bundle.selected)
        self.assertTrue(all(item.chunk.scientific_name == "Avis silva" for item in bundle.selected))
        self.assertTrue(all(item.chunk.field == "distribution" for item in bundle.selected))

    def test_missing_field_does_not_use_another_field_as_substitute(self):
        bundle = self.builder.build("Avis litus 的保护情况如何？")
        self.assertFalse(bundle.selected)
        self.assertIn("target_field_has_no_evidence", bundle.warnings)

    def test_visibly_truncated_tail_is_removed_before_model(self):
        records = [dict(RECORDS[0])]
        records[0]["diet"] = "It eats insects, but..."
        builder = ContextBuilder(BirdRetriever.build(build_chunks(records)))
        bundle = builder.build("What does Avis silva eat?")
        self.assertTrue(bundle.selected)
        self.assertEqual(bundle.selected[0].text_for_context, "It eats insects.")
        self.assertNotIn("but", bundle.context_text)

    def test_context_has_source_and_evidence_number(self):
        bundle = self.builder.build("What does Avis silva eat?")
        self.assertIn("[E1]", bundle.context_text)
        self.assertIn("Source URL: https://example.com/forest", bundle.context_text)

    def test_context_respects_character_limit(self):
        bundle = self.builder.build("Tell me about Avis silva", max_chars=200)
        self.assertLessEqual(len(bundle.context_text), 200)

    def test_context_run_can_be_saved(self):
        bundle = self.builder.build("What does Avis silva eat?")
        with TemporaryDirectory() as directory:
            path = append_context_log(bundle, Path(directory) / "runs.jsonl")
            saved = json.loads(path.read_text(encoding="utf-8").strip())
        self.assertEqual(saved["query"], "What does Avis silva eat?")

    def test_small_spelling_error_can_be_matched(self):
        bundle = self.builder.build("Where is Avis sliva distributed?")
        self.assertTrue(bundle.selected)
        self.assertEqual(bundle.selected[0].chunk.scientific_name, "Avis silva")
        self.assertIn("species_name_fuzzy_matched", bundle.warnings)

    def test_missing_species_stops_instead_of_guessing(self):
        bundle = self.builder.build("它吃什么？")
        self.assertFalse(bundle.selected)
        self.assertIn("target_species_not_identified", bundle.warnings)

    def test_multiple_species_stop_instead_of_mixing_evidence(self):
        bundle = self.builder.build("Compare Avis silva and Avis litus habitat")
        self.assertFalse(bundle.selected)
        self.assertIn("multiple_species_detected", bundle.warnings)

    def test_curated_alias_can_identify_species(self):
        with TemporaryDirectory() as directory:
            alias_path = Path(directory) / "aliases.json"
            alias_path.write_text(
                json.dumps([{"scientific_name": "Avis silva", "aliases": ["测试林鸟"]}]),
                encoding="utf-8",
            )
            builder = ContextBuilder(self.builder.retriever, aliases_path=alias_path)
            bundle = builder.build("测试林鸟的栖息地是什么？")
        self.assertTrue(bundle.selected)
        self.assertEqual(bundle.selected[0].chunk.scientific_name, "Avis silva")


if __name__ == "__main__":
    unittest.main()
