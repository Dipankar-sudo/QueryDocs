import unittest

import numpy as np

from rag_core import (
    UNKNOWN_ANSWER,
    CitationValidationError,
    citations_are_valid,
    chunk_text,
    extract_text,
    retrieve,
    source_label,
)


class FakeUploadedFile:
    def __init__(self, name, content):
        self.name = name
        self.content = content

    def getvalue(self):
        return self.content


class FakeModel:
    def encode(self, texts, **kwargs):
        return np.asarray([[1.0, 0.0] for _ in texts], dtype="float32")


class FakeIndex:
    def search(self, query_vector, limit):
        self.query_vector = query_vector
        self.limit = limit
        return (
            np.asarray([[0.95, 0.72]], dtype="float32"),
            np.asarray([[1, 0]], dtype="int64"),
        )


class ChunkTextTests(unittest.TestCase):
    def test_chunks_text_with_expected_size_and_ids(self):
        chunks = chunk_text("one two three four five six", "notes.txt", 3, 1)

        self.assertEqual(
            [chunk["text"] for chunk in chunks],
            ["one two three", "three four five", "five six"],
        )
        self.assertEqual([chunk["chunk_id"] for chunk in chunks], [1, 2, 3])

    def test_overlap_is_preserved_between_chunks(self):
        chunks = chunk_text("a b c d e f", "notes.txt", 4, 2)

        first_words = chunks[0]["text"].split()
        second_words = chunks[1]["text"].split()
        self.assertEqual(first_words[-2:], second_words[:2])

    def test_overlap_must_be_less_than_chunk_size(self):
        for overlap in (3, 4):
            with self.subTest(overlap=overlap):
                with self.assertRaisesRegex(ValueError, "smaller than chunk size"):
                    chunk_text("one two three", "notes.txt", 3, overlap)

    def test_empty_document_produces_no_chunks(self):
        segments = extract_text(FakeUploadedFile("empty.txt", b""))

        self.assertEqual(segments, [{"text": "", "page": None}])
        self.assertEqual(chunk_text(segments[0]["text"], "empty.txt"), [])


class RetrievalTests(unittest.TestCase):
    def test_retrieval_returns_ranked_chunks(self):
        chunks = [
            {"text": "first passage", "source": "notes.txt", "page": None, "chunk_id": 1},
            {"text": "best passage", "source": "guide.pdf", "page": 2, "chunk_id": 1},
        ]
        index = FakeIndex()

        results = retrieve("question", chunks, index, FakeModel(), k=2)

        self.assertEqual([item["text"] for item in results], ["best passage", "first passage"])
        self.assertAlmostEqual(results[0]["score"], 0.95, places=6)
        self.assertAlmostEqual(results[1]["score"], 0.72, places=6)
        self.assertEqual(index.limit, 2)

    def test_source_and_page_metadata_survive_retrieval(self):
        chunks = [
            {"text": "first passage", "source": "notes.txt", "page": None, "chunk_id": 1},
            {"text": "best passage", "source": "guide.pdf", "page": 2, "chunk_id": 1},
        ]

        result = retrieve("question", chunks, FakeIndex(), FakeModel(), k=1)[0]

        self.assertEqual(result["source"], "guide.pdf")
        self.assertEqual(result["page"], 2)
        self.assertEqual(source_label(result), "[Source: guide.pdf | Page: 2 | Chunk: 1]")

    def test_citations_must_match_retrieved_sources(self):
        retrieved = [{
            "text": "A passage.",
            "source": "guide.pdf",
            "page": 2,
            "chunk_id": 1,
        }]
        valid_answer = "A grounded answer [Source: guide.pdf | Page: 2 | Chunk: 1]"
        invented_answer = "An answer [Source: other.pdf | Page: 1 | Chunk: 1]"

        self.assertTrue(citations_are_valid(valid_answer, retrieved))
        self.assertFalse(citations_are_valid(invented_answer, retrieved))
        self.assertTrue(citations_are_valid(UNKNOWN_ANSWER, retrieved))


if __name__ == "__main__":
    unittest.main()