"""RAG pipeline for reading a CV, chunking text, indexing vectors, and retrieving context."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import re
from typing import BinaryIO

import numpy as np
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import normalize

try:
    import faiss  # type: ignore[import-not-found]

    HAS_FAISS = True
except ImportError:
    faiss = None
    HAS_FAISS = False


DEFAULT_PDF_PATH = Path("cv.pdf")
DEFAULT_TEXT_PATH = Path("cv_text.md")


@dataclass(frozen=True)
class DocumentChunk:
    """A retrievable chunk of text from the CV."""

    chunk_id: int
    section: str
    content: str
    source: str


@dataclass(frozen=True)
class RetrievedChunk:
    """A chunk paired with its cosine similarity score."""

    chunk: DocumentChunk
    score: float


@dataclass(frozen=True)
class LoadedCV:
    """Loaded CV text plus metadata about how it was extracted."""

    text: str
    source_name: str
    used_fallback: bool
    note: str | None = None


def extract_text_from_pdf(source: Path | BinaryIO | bytes) -> str:
    """Extract text from a text-based PDF using pypdf."""
    if isinstance(source, bytes):
        reader = PdfReader(BytesIO(source))
    else:
        reader = PdfReader(source)

    pages: list[str] = []
    for page in reader.pages:
        page_text = (page.extract_text() or "").strip()
        if page_text:
            pages.append(page_text)
    return "\n\n".join(pages).strip()


def load_uploaded_cv(filename: str, data: bytes) -> LoadedCV:
    """Load an uploaded PDF, TXT, or Markdown CV."""
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        text = extract_text_from_pdf(data)
        if len(text.strip()) < 20:
            raise ValueError(
                f"No extractable text was found in '{filename}'. "
                "It appears to be an image-based or scanned PDF. "
                "Please upload a text-based PDF or a .txt / .md version of your CV."
            )
        return LoadedCV(text=text, source_name=filename, used_fallback=False)

    if suffix in {".txt", ".md"}:
        text = data.decode("utf-8", errors="replace").strip()
        if not text:
            raise ValueError(f"The uploaded file '{filename}' is empty.")
        return LoadedCV(text=text, source_name=filename, used_fallback=False)

    raise ValueError(
        f"Unsupported file type '{suffix}'. Please upload a .pdf, .txt, or .md file."
    )


def load_local_cv(
    pdf_path: Path = DEFAULT_PDF_PATH,
    fallback_text_path: Path = DEFAULT_TEXT_PATH,
) -> LoadedCV:
    """Load the local CV PDF, falling back to cv_text.md if the PDF is image-based."""
    pdf_note: str | None = None

    if pdf_path.exists():
        pdf_text = extract_text_from_pdf(pdf_path)
        if len(pdf_text.strip()) >= 20:
            return LoadedCV(text=pdf_text, source_name=pdf_path.name, used_fallback=False)
        pdf_note = (
            f"'{pdf_path.name}' contains no extractable text (it appears to be image-based). "
            f"Loaded companion text file '{fallback_text_path.name}' instead."
        )

    if fallback_text_path.exists():
        fallback_text = fallback_text_path.read_text(encoding="utf-8").strip()
        if fallback_text:
            return LoadedCV(
                text=fallback_text,
                source_name=fallback_text_path.name,
                used_fallback=pdf_note is not None,
                note=pdf_note,
            )

    raise FileNotFoundError(
        f"Could not load usable CV text from '{pdf_path}' or '{fallback_text_path}'. "
        "Upload a text-based PDF, .txt, or .md file in the sidebar."
    )


def _split_long_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split long plain text into overlapping windows."""
    cleaned = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    step = max(chunk_size - chunk_overlap, 1)
    while start < len(cleaned):
        end = start + chunk_size
        if end < len(cleaned):
            # Prefer breaking on a paragraph, line, or space boundary.
            boundary = max(
                cleaned.rfind("\n\n", start, end),
                cleaned.rfind("\n", start, end),
                cleaned.rfind(" ", start, end),
            )
            if boundary > start + chunk_size // 2:
                end = boundary
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(cleaned):
            break
        start = max(end - chunk_overlap, start + step // 2)
    return chunks


def chunk_cv_text(
    text: str,
    source_name: str,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> list[DocumentChunk]:
    """Chunk Markdown CVs by section headings, or plain text by overlapping windows."""
    chunks: list[DocumentChunk] = []
    heading_matches = list(re.finditer(r"^(#{1,3})\s+(.+)$", text, flags=re.MULTILINE))

    if len(heading_matches) >= 2:
        doc_title = ""
        for idx, match in enumerate(heading_matches):
            level = len(match.group(1))
            heading = match.group(2).strip()
            body_start = match.end()
            body_end = (
                heading_matches[idx + 1].start()
                if idx + 1 < len(heading_matches)
                else len(text)
            )
            body = text[body_start:body_end].strip()

            if level == 1:
                doc_title = heading
                if not body:
                    continue

            section_name = heading
            prefix = f"{doc_title} — {section_name}" if doc_title and level > 1 else section_name
            full_section = f"{prefix}\n{body}" if body else prefix

            for part in _split_long_text(full_section, chunk_size, chunk_overlap):
                chunks.append(
                    DocumentChunk(
                        chunk_id=len(chunks),
                        section=section_name,
                        content=part,
                        source=source_name,
                    )
                )
        if chunks:
            return chunks

    for idx, part in enumerate(_split_long_text(text, chunk_size, chunk_overlap)):
        chunks.append(
            DocumentChunk(
                chunk_id=idx,
                section=f"Section {idx + 1}",
                content=part,
                source=source_name,
            )
        )
    return chunks


class CVVectorIndex:
    """Vector index using FAISS when available (Python <= 3.14) and NumPy otherwise."""

    def __init__(self, chunks: list[DocumentChunk]) -> None:
        if not chunks:
            raise ValueError("Cannot build a vector index from zero chunks.")

        self.chunks = chunks
        # Combine word tokens (including 1-character tokens like "C") with char n-grams
        # so short technical terms and minor typos both retrieve well.
        self._vectorizer = FeatureUnion(
            [
                (
                    "word",
                    TfidfVectorizer(
                        ngram_range=(1, 2),
                        stop_words="english",
                        token_pattern=r"(?u)\b\w+\b",
                        sublinear_tf=True,
                    ),
                ),
                (
                    "char",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        sublinear_tf=True,
                    ),
                ),
            ]
        )

        texts = [f"{chunk.section}\n{chunk.content}" for chunk in chunks]
        raw_matrix = self._vectorizer.fit_transform(texts).toarray().astype(np.float32)
        self._matrix = normalize(raw_matrix, norm="l2", axis=1).astype(np.float32)

        self._faiss_index = None
        if HAS_FAISS and faiss is not None:
            index = faiss.IndexFlatIP(self._matrix.shape[1])
            index.add(self._matrix)
            self._faiss_index = index
            self.backend = "FAISS (IndexFlatIP)"
        else:
            self.backend = "NumPy (cosine similarity)"

    def search(self, query: str, top_k: int = 3) -> list[RetrievedChunk]:
        """Return the top_k most relevant CV chunks for the query."""
        cleaned_query = query.strip()
        if not cleaned_query:
            return []

        k = max(1, min(top_k, len(self.chunks)))
        q_raw = self._vectorizer.transform([cleaned_query]).toarray().astype(np.float32)
        q_vec = normalize(q_raw, norm="l2", axis=1).astype(np.float32)

        if self._faiss_index is not None:
            scores, indices = self._faiss_index.search(q_vec, k)
            ranked = zip(indices[0].tolist(), scores[0].tolist())
        else:
            sim_scores = self._matrix @ q_vec[0]
            top_indices = np.argsort(sim_scores)[::-1][:k]
            ranked = ((int(idx), float(sim_scores[idx])) for idx in top_indices)

        return [
            RetrievedChunk(chunk=self.chunks[idx], score=score)
            for idx, score in ranked
            if idx >= 0
        ]


def build_rag_prompt(question: str, retrieved: list[RetrievedChunk]) -> list[dict[str, str]]:
    """Build grounded chat messages for the Groq LLM from retrieved CV chunks."""
    if retrieved:
        context_blocks = [
            f"[Excerpt {i} | Section: {item.chunk.section} | Score: {item.score:.2f}]\n"
            f"{item.chunk.content}"
            for i, item in enumerate(retrieved, start=1)
        ]
        context_text = "\n\n".join(context_blocks)
    else:
        context_text = "(No matching excerpts found in the CV.)"

    system_prompt = (
        "You are a helpful personal AI assistant that answers questions strictly about the "
        "person described in the provided CV excerpts. "
        "Follow these rules:\n"
        "- Only state facts that are directly supported by the CV excerpts.\n"
        "- Do not invent degrees, jobs, projects, URLs, or skills.\n"
        "- If the CV excerpts do not contain the answer, clearly say that the CV does not "
        "mention that information.\n"
        "- Keep answers clear, friendly, and concise."
    )

    user_prompt = (
        f"CV excerpts:\n{context_text}\n\n"
        f"Question: {question}\n\n"
        "Answer using only the CV excerpts above."
    )

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def format_retrieval_preview(
    retrieved: list[RetrievedChunk],
    *,
    show_preview_banner: bool = True,
) -> str:
    """Format retrieved CV excerpts for preview mode or as a fallback after an API error."""
    if not retrieved:
        if show_preview_banner:
            return (
                "No matching sections were found in the CV.\n\n"
                "Add your `GROQ_API_KEY` in the sidebar or `.env` file to enable full AI answers."
            )
        return "No matching sections were found in the CV."

    lines: list[str] = []
    if show_preview_banner:
        lines.extend(
            [
                "**Preview mode (no Groq API key configured yet)** — here are the most relevant "
                "CV excerpts retrieved by the RAG pipeline:",
                "",
            ]
        )
    for item in retrieved:
        lines.append(f"**{item.chunk.section}** (similarity `{item.score:.2f}`)")
        lines.append(item.chunk.content)
        lines.append("")
    if show_preview_banner:
        lines.append(
            "To generate natural conversational answers, paste your Groq API key in the sidebar "
            "or add `GROQ_API_KEY=...` to a `.env` file and rerun."
        )
    return "\n".join(lines).strip()
