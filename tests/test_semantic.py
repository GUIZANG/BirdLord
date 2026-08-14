from __future__ import annotations

import unittest

import numpy as np

from birdlord.retrieval import build_chunks
from birdlord.semantic import SemanticRetriever, semantic_document
from test_retrieval import RECORDS


class FakeMeaningModel:
    """Small predictable replacement so tests do not load the real model."""

    def encode(self, texts, **kwargs):
        vectors = []
        for text in texts:
            if text.startswith("Bird: Test Coast Bird") or text.startswith("Where"):
                vectors.append([1.0, 0.0])
            else:
                vectors.append([0.0, 1.0])
        return np.asarray(vectors, dtype="float32")


class SemanticRetrieverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.chunks = build_chunks(RECORDS)
        cls.retriever = SemanticRetriever.build(
            cls.chunks, model=FakeMeaningModel(), show_progress=False
        )

    def test_document_contains_species_field_and_evidence(self):
        text = semantic_document(self.chunks[0])
        self.assertIn("Avis silva", text)
        self.assertIn("Information type", text)
        self.assertIn(self.chunks[0].text, text)

    def test_exact_species_name_is_kept_as_a_boundary(self):
        results = self.retriever.search("Where is Avis silva found?", top_k=3)
        self.assertTrue(results)
        self.assertTrue(all(result.chunk.scientific_name == "Avis silva" for result in results))

    def test_empty_query_is_rejected(self):
        with self.assertRaises(ValueError):
            self.retriever.search(" ")


if __name__ == "__main__":
    unittest.main()
