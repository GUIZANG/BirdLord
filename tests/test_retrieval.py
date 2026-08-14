from __future__ import annotations

import unittest

from birdlord.retrieval import BirdRetriever, build_chunks, expand_query


RECORDS = [
    {
        "name": "Test Forest Bird",
        "scientific_name": "Avis silva",
        "description": "A small test bird.",
        "habitat": "It lives in wet tropical forests.",
        "behavior": "",
        "diet": "It feeds on seeds.",
        "distribution": "It occurs in Testland.",
        "conservation": "It is threatened by habitat loss.",
        "source": ["TestSource"],
        "provenance": {
            field: [{"provider": "TestSource", "url": "https://example.com/forest", "method": "direct_source"}]
            for field in ("description", "habitat", "diet", "distribution", "conservation")
        },
        "quality": {"review_required": False},
    },
    {
        "name": "Test Coast Bird",
        "scientific_name": "Avis litus",
        "description": "A coastal test bird.",
        "habitat": "It lives on rocky coasts.",
        "behavior": "",
        "diet": "It feeds on fish.",
        "distribution": "It occurs in Exampleland.",
        "conservation": "",
        "source": ["TestSource"],
        "provenance": {
            field: [{"provider": "TestSource", "url": "https://example.com/coast", "method": "direct_source"}]
            for field in ("description", "habitat", "diet", "distribution")
        },
        "quality": {"review_required": False},
    },
]


class RetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.chunks = build_chunks(RECORDS, max_description_chars=80)
        cls.retriever = BirdRetriever.build(cls.chunks)

    def test_empty_fields_do_not_become_chunks(self):
        self.assertFalse(any(chunk.field == "behavior" for chunk in self.chunks))

    def test_sources_are_preserved(self):
        self.assertEqual(self.chunks[0].sources, ("TestSource",))
        self.assertEqual(self.chunks[0].source_urls, ("https://example.com/forest",))

    def test_review_flag_belongs_to_the_specific_field(self):
        record = dict(RECORDS[0])
        record["quality"] = {
            "review_required": True,
            "warnings": ["truncated_description"],
        }
        chunks = build_chunks([record])
        description = next(chunk for chunk in chunks if chunk.field == "description")
        distribution = next(chunk for chunk in chunks if chunk.field == "distribution")
        self.assertTrue(description.review_required)
        self.assertFalse(distribution.review_required)

    def test_specific_species_and_field_are_retrieved(self):
        results = self.retriever.search("Where is Avis silva distributed?", top_k=3)
        self.assertTrue(
            any(r.chunk.scientific_name == "Avis silva" and r.chunk.field == "distribution" for r in results)
        )

    def test_chinese_intent_is_expanded(self):
        self.assertIn("conservation", expand_query("Avis silva 的保护情况"))

    def test_empty_query_is_rejected(self):
        with self.assertRaises(ValueError):
            self.retriever.search("  ")

    def test_similarity_score_stays_in_zero_to_one_range(self):
        results = self.retriever.search("Avis silva habitat", top_k=3)
        self.assertTrue(results)
        self.assertTrue(all(0.0 <= result.score <= 1.0 for result in results))


if __name__ == "__main__":
    unittest.main()
