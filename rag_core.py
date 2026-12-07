import io
import re

import numpy as np


UNKNOWN_ANSWER = "I don't know based on the uploaded documents."

_PACKAGE_NAMES = {
    "docx": "python-docx",
    "faiss": "faiss-cpu",
    "groq": "groq",
    "pypdf": "pypdf",
    "sentence_transformers": "sentence-transformers",
}


class MissingDependencyError(ImportError):
    """Raised when an optional document or RAG dependency is unavailable."""


class CitationValidationError(ValueError):
    """Raised when the generated answer contains citations outside the retrieved source set."""


def dependency_install_message(module_name):
    package_name = _PACKAGE_NAMES.get(
        module_name, module_name or "required package"
    )
    return (
        f"Missing Python dependency '{package_name}'. Activate the project environment "
        "and run `python -m pip install -r requirements.txt`."
    )


def extract_text(uploaded_file):
    """Extract text segments, retaining PDF page numbers when available."""
    suffix = uploaded_file.name.lower().rsplit(".", 1)[-1]
    raw = uploaded_file.getvalue()

    if suffix == "pdf":
        try:
            from pypdf import PdfReader
        except ModuleNotFoundError as exc:
            raise MissingDependencyError(
                dependency_install_message(exc.name)
            ) from exc

        reader = PdfReader(io.BytesIO(raw))
        segments = []
        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                segments.append({"text": text, "page": page_number})
        return segments

    if suffix == "txt":
        return [
            {
                "text": raw.decode("utf-8", errors="replace"),
                "page": None,
            }
        ]

    if suffix == "docx":
        try:
            from docx import Document
        except ModuleNotFoundError as exc:
            raise MissingDependencyError(
                dependency_install_message(exc.name)
            ) from exc

        document = Document(io.BytesIO(raw))
        text = "\n".join(
            paragraph.text
            for paragraph in document.paragraphs
            if paragraph.text.strip()
        )
        return [{"text": text, "page": None}]

    raise ValueError(f"Unsupported file type: {suffix}")


def chunk_text(text, source, chunk_words=250, overlap_words=40, page=None):
    if chunk_words <= 0:
        raise ValueError("Chunk size must be greater than zero.")
    if overlap_words < 0:
        raise ValueError("Chunk overlap cannot be negative.")
    if overlap_words >= chunk_words:
        raise ValueError("Chunk overlap must be smaller than chunk size.")

    words = text.split()
    if not words:
        return []

    chunks = []
    step = chunk_words - overlap_words

    for start in range(0, len(words), step):
        part = words[start : start + chunk_words]
        chunks.append(
            {
                "text": " ".join(part),
                "source": source,
                "page": page,
                "chunk_id": len(chunks) + 1,
            }
        )
        if start + chunk_words >= len(words):
            break

    return chunks


def build_index(chunks, model):
    if not chunks:
        raise ValueError("Cannot build a knowledge base without text chunks.")

    try:
        import faiss
    except ModuleNotFoundError as exc:
        raise MissingDependencyError(
            dependency_install_message(exc.name)
        ) from exc

    texts = [chunk["text"] for chunk in chunks]
    vectors = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    vectors = np.asarray(vectors, dtype="float32")

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def retrieve(question, chunks, index, model, k=4):
    if k <= 0:
        raise ValueError("The number of retrieved chunks must be greater than zero.")
    if not chunks:
        return []

    query_vector = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    query_vector = np.asarray(query_vector, dtype="float32")

    scores, ids = index.search(query_vector, min(k, len(chunks)))

    results = []
    for score, chunk_id in zip(scores[0], ids[0]):
        if chunk_id >= 0:
            result = dict(chunks[int(chunk_id)])
            result["score"] = float(score)
            results.append(result)

    return results


def source_label(chunk):
    label = f"[Source: {chunk['source']}"
    if chunk.get("page") is not None:
        label += f" | Page: {chunk['page']}"
    return f"{label} | Chunk: {chunk['chunk_id']}]"


def citations_are_valid(answer, retrieved):
    """Ensure every source citation in the answer exactly matches a retrieved chunk."""
    if answer.strip() == UNKNOWN_ANSWER:
        return True

    citations = re.findall(r"\[Source:[^\]]+\]", answer)
    if not citations:
        return False

    allowed_citations = {source_label(chunk) for chunk in retrieved}
    return all(citation in allowed_citations for citation in citations)
