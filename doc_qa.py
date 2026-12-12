"""TXON Task 02: Text Keyword Search & Document Q&A.

Loads a collection of local `.txt` documents, splits them into paragraphs or
lines, retrieves top matching passages via TF-IDF cosine similarity or keyword
matching, and passes only the retrieved context + user question to an LLM
(OpenAI API, Hugging Face Inference API, or grounded local fallback).
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_OPENAI_URL = "https://api.openai.com/v1/chat/completions"
DEFAULT_HF_MODEL = "Qwen/Qwen2.5-7B-Instruct"
NOT_FOUND_RESPONSE = "I cannot find the answer in the provided documents."

SYSTEM_PROMPT = (
    "You are a helpful Document Question-Answering assistant. Answer the user's "
    "question STRICTLY using the provided context paragraphs. Always cite the "
    "source filename in square brackets, e.g., [02_engineering_handbook.txt]. "
    "Do NOT rely on outside knowledge or speculate. If the context does not "
    f"contain the answer, respond exactly with: \"{NOT_FOUND_RESPONSE}\""
)

USER_PROMPT_TEMPLATE = (
    "Context Passages:\n"
    "{context}\n\n"
    "Question: {question}\n\n"
    "Answer strictly based on the Context Passages above:"
)

STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
        "for", "from", "how", "i", "in", "is", "it", "of", "on", "or", "that",
        "the", "their", "this", "to", "was", "what", "when", "where", "which",
        "who", "why", "will", "with",
    }
)


@dataclass(frozen=True)
class DocumentChunk:
    """Represents a single paragraph or line extracted from a text file."""

    doc_name: str
    chunk_index: int
    text: str


@dataclass(frozen=True)
class SearchMatch:
    """Represents a retrieved passage along with its similarity score."""

    chunk: DocumentChunk
    score: float
    matched_terms: tuple[str, ...] = ()


@dataclass(frozen=True)
class QAResult:
    """Complete Document Q&A response with retrieved evidence and metadata."""

    question: str
    answer: str
    matches: tuple[SearchMatch, ...]
    provider: str
    model: str
    retrieval_method: str
    used_fallback: bool = False


def load_env_file(env_path: Path | None = None) -> None:
    """Load KEY=VALUE pairs from a local .env file if present."""
    candidate = env_path or Path(__file__).resolve().parent / ".env"
    if not candidate.is_file():
        return
    for raw_line in candidate.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


def split_text_into_chunks(
    text: str, doc_name: str, split_mode: str = "paragraphs"
) -> list[DocumentChunk]:
    """Split a document string into normalized paragraph or line chunks."""
    mode = split_mode.lower()
    if mode == "paragraphs":
        raw_parts = re.split(r"\r?\n\s*\r?\n", text.strip())
        parts = [re.sub(r"\s+", " ", part).strip() for part in raw_parts]
    elif mode == "lines":
        parts = [line.strip() for line in text.splitlines()]
    else:
        raise ValueError(f"Unsupported split_mode: {split_mode}")

    return [
        DocumentChunk(doc_name=doc_name, chunk_index=idx, text=part)
        for idx, part in enumerate(parts, start=1)
        if part
    ]


def load_documents(
    docs_dir: str | Path, split_mode: str = "paragraphs"
) -> list[DocumentChunk]:
    """Load all .txt files from docs_dir and split them into chunks."""
    directory = Path(docs_dir)
    if not directory.is_dir():
        raise FileNotFoundError(f"Documents directory not found: {directory}")

    txt_files = sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() == ".txt")
    if not txt_files:
        raise FileNotFoundError(f"No .txt files found in: {directory}")

    chunks: list[DocumentChunk] = []
    for file_path in txt_files:
        content = file_path.read_text(encoding="utf-8")
        chunks.extend(split_text_into_chunks(content, file_path.name, split_mode=split_mode))

    if not chunks:
        raise ValueError(f"All .txt files in {directory} are empty.")
    return chunks


def _tokenize_keywords(text: str) -> list[str]:
    tokens = re.findall(r"[a-zA-Z0-9]+", text.lower())
    filtered = [t for t in tokens if t not in STOPWORDS and len(t) > 1]
    return filtered or tokens


def _keyword_score(query: str, chunk_text: str) -> tuple[float, tuple[str, ...]]:
    query_terms = list(dict.fromkeys(_tokenize_keywords(query)))
    if not query_terms:
        return 0.0, ()
    chunk_tokens = set(re.findall(r"[a-zA-Z0-9]+", chunk_text.lower()))
    matched = tuple(term for term in query_terms if term in chunk_tokens)
    overlap_ratio = len(matched) / len(query_terms)

    # Small bonus if multi-word query phrase appears contiguously.
    phrase = " ".join(query_terms)
    normalized_chunk = " ".join(re.findall(r"[a-zA-Z0-9]+", chunk_text.lower()))
    phrase_bonus = 0.15 if len(query_terms) >= 2 and phrase in normalized_chunk else 0.0
    return min(1.0, overlap_ratio + phrase_bonus), matched


def _tfidf_scores(query: str, chunks: Sequence[DocumentChunk]) -> list[float]:
    corpus = [chunk.text for chunk in chunks]
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    try:
        doc_matrix = vectorizer.fit_transform(corpus)
        query_vec = vectorizer.transform([query])
        sims = cosine_similarity(query_vec, doc_matrix).flatten()
        return [float(score) for score in sims]
    except ValueError:
        return [0.0 for _ in chunks]


def search_chunks(
    query: str,
    chunks: Sequence[DocumentChunk],
    top_k: int = 3,
    method: str = "hybrid",
    min_score: float = 0.05,
) -> list[SearchMatch]:
    """Rank and return top-k relevant document chunks for the given query."""
    cleaned_query = query.strip()
    if not cleaned_query:
        raise ValueError("Search query cannot be empty.")
    if not chunks:
        return []

    mode = method.lower()
    if mode not in {"tfidf", "keyword", "hybrid"}:
        raise ValueError(f"Unsupported retrieval method: {method}")

    tfidf_vals = _tfidf_scores(cleaned_query, chunks) if mode in {"tfidf", "hybrid"} else [0.0] * len(chunks)

    scored_matches: list[SearchMatch] = []
    for idx, chunk in enumerate(chunks):
        kw_score, matched_terms = _keyword_score(cleaned_query, chunk.text)
        if mode == "tfidf":
            final_score = tfidf_vals[idx]
        elif mode == "keyword":
            final_score = kw_score
        else:
            final_score = 0.65 * tfidf_vals[idx] + 0.35 * kw_score

        if final_score >= min_score:
            scored_matches.append(
                SearchMatch(
                    chunk=chunk,
                    score=round(final_score, 4),
                    matched_terms=matched_terms,
                )
            )

    scored_matches.sort(key=lambda item: item.score, reverse=True)
    return scored_matches[:top_k]


def format_context_block(matches: Sequence[SearchMatch]) -> str:
    """Format retrieved chunks into numbered, cited context passages."""
    sections = []
    for match in matches:
        c = match.chunk
        sections.append(
            f"[Source: {c.doc_name} | Chunk #{c.chunk_index} | Score: {match.score:.3f}]\n{c.text}"
        )
    return "\n\n".join(sections)


def build_qa_messages(question: str, matches: Sequence[SearchMatch]) -> list[dict[str, str]]:
    """Build strict context-grounded system and user messages."""
    context_text = format_context_block(matches) if matches else "(No matching passages found.)"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": USER_PROMPT_TEMPLATE.format(
                context=context_text,
                question=question.strip(),
            ),
        },
    ]


def answer_with_openai(
    messages: list[dict[str, str]],
    api_key: str,
    model: str = DEFAULT_OPENAI_MODEL,
    api_url: str = DEFAULT_OPENAI_URL,
    timeout: int = 30,
) -> str:
    """Generate a grounded answer using the OpenAI Chat Completions API."""
    if not api_key:
        raise ValueError("OPENAI_API_KEY is required for OpenAI provider.")
    response = requests.post(
        api_url,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": model,
            "messages": messages,
            "temperature": 0.1,
            "max_tokens": 350,
        },
        timeout=timeout,
    )
    if response.status_code >= 400:
        raise RuntimeError(
            f"OpenAI API error ({response.status_code}): {response.text[:300]}"
        )
    data = response.json()
    try:
        return data["choices"][0]["message"]["content"].strip()
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"Unexpected OpenAI response structure: {data}") from exc


def answer_with_huggingface(
    messages: list[dict[str, str]],
    api_key: str,
    model: str = DEFAULT_HF_MODEL,
    timeout: float = 45.0,
) -> str:
    """Generate a grounded answer using the Hugging Face Inference API."""
    if not api_key:
        raise ValueError("HF_TOKEN is required for Hugging Face provider.")
    from huggingface_hub import InferenceClient

    client = InferenceClient(model=model, api_key=api_key, timeout=timeout)
    response = client.chat_completion(
        messages=messages,
        model=model,
        max_tokens=350,
        temperature=0.1,
    )
    content = response.choices[0].message.content
    if not content or not content.strip():
        raise RuntimeError("Hugging Face API returned an empty response.")
    return content.strip()


def answer_locally_from_context(
    question: str, matches: Sequence[SearchMatch]
) -> str:
    """Strictly extractive local Q&A fallback using only retrieved passages."""
    if not matches:
        return NOT_FOUND_RESPONSE

    query_terms = set(_tokenize_keywords(question))
    ranked_sentences: list[tuple[float, str, str]] = []
    for match in matches:
        sentences = re.split(r"(?<=[.!?])\s+", match.chunk.text.strip())
        for sent in sentences:
            clean_sent = sent.strip()
            if not clean_sent:
                continue
            sent_tokens = set(re.findall(r"[a-zA-Z0-9]+", clean_sent.lower()))
            overlap = len(query_terms & sent_tokens) / max(len(query_terms), 1)
            combined = 0.6 * overlap + 0.4 * match.score
            if overlap > 0 or match.score >= 0.25:
                ranked_sentences.append((combined, clean_sent, match.chunk.doc_name))

    if not ranked_sentences:
        return NOT_FOUND_RESPONSE

    ranked_sentences.sort(key=lambda item: item[0], reverse=True)
    top_score = ranked_sentences[0][0]
    selected = [ranked_sentences[0]]
    for candidate in ranked_sentences[1:3]:
        if candidate[0] >= max(0.22, top_score * 0.6):
            selected.append(candidate)
            break
    formatted = " ".join(f"{sentence} [{source}]" for _, sentence, source in selected)
    return formatted


def _get_api_keys() -> tuple[str, str]:
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    hf_key = (
        os.getenv("HF_TOKEN", "").strip()
        or os.getenv("HUGGINGFACEHUB_API_TOKEN", "").strip()
    )
    return openai_key, hf_key


def _resolve_provider(requested: str, openai_key: str, hf_key: str) -> tuple[str, bool]:
    choice = requested.lower()
    if choice == "auto":
        if openai_key:
            return "openai", False
        if hf_key:
            return "huggingface", False
        return "local", True
    if choice == "openai":
        if not openai_key:
            raise ValueError("OPENAI_API_KEY is not set.")
        return "openai", False
    if choice == "huggingface":
        if not hf_key:
            raise ValueError("HF_TOKEN (or HUGGINGFACEHUB_API_TOKEN) is not set.")
        return "huggingface", False
    if choice == "local":
        return "local", False
    raise ValueError(f"Unsupported provider: {requested}")


def answer_question(
    question: str,
    chunks: Sequence[DocumentChunk],
    top_k: int = 3,
    method: str = "hybrid",
    provider: str = "auto",
    model: str | None = None,
    min_score: float = 0.08,
) -> QAResult:
    """Retrieve matching paragraphs and generate a strictly context-grounded answer."""
    load_env_file()
    matches = search_chunks(
        query=question,
        chunks=chunks,
        top_k=top_k,
        method=method,
        min_score=min_score,
    )
    openai_key, hf_key = _get_api_keys()
    active_provider, used_fallback = _resolve_provider(provider, openai_key, hf_key)

    if not matches:
        return QAResult(
            question=question.strip(),
            answer=NOT_FOUND_RESPONSE,
            matches=(),
            provider=active_provider,
            model=model or ("extractive-context-v1" if active_provider == "local" else DEFAULT_OPENAI_MODEL),
            retrieval_method=method,
            used_fallback=used_fallback,
        )

    messages = build_qa_messages(question, matches)
    if active_provider == "openai":
        active_model = model or DEFAULT_OPENAI_MODEL
        answer = answer_with_openai(messages, api_key=openai_key, model=active_model)
    elif active_provider == "huggingface":
        active_model = model or DEFAULT_HF_MODEL
        answer = answer_with_huggingface(messages, api_key=hf_key, model=active_model)
    else:
        active_model = "extractive-context-v1"
        answer = answer_locally_from_context(question, matches)

    return QAResult(
        question=question.strip(),
        answer=answer,
        matches=tuple(matches),
        provider=active_provider,
        model=active_model,
        retrieval_method=method,
        used_fallback=used_fallback,
    )


def format_qa_output(result: QAResult) -> str:
    """Format retrieved passages and answer cleanly for terminal display."""
    lines = [
        "=" * 68,
        f"Question : {result.question}",
        f"Search   : {result.retrieval_method} | Matches: {len(result.matches)}",
        f"Provider : {result.provider} ({result.model})",
    ]
    if result.used_fallback:
        lines.append(
            "Notice   : No OPENAI_API_KEY or HF_TOKEN set; using local context extractor."
        )
    lines.append("-" * 68)
    if result.matches:
        lines.append("Matched Context Passages:")
        for idx, m in enumerate(result.matches, start=1):
            terms = ", ".join(m.matched_terms) if m.matched_terms else "semantic tfidf"
            lines.append(
                f"  {idx}. [{m.chunk.doc_name} §{m.chunk.chunk_index}] "
                f"(score={m.score:.3f}, terms={terms})"
            )
            lines.append(f"     {m.chunk.text}")
    else:
        lines.append("Matched Context Passages: None above similarity threshold.")
    lines.extend(["-" * 68, f"Answer: {result.answer}", "=" * 68])
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser."""
    default_docs = Path(__file__).resolve().parent / "documents"
    parser = argparse.ArgumentParser(
        description="TXON 02: Keyword/TF-IDF Document Search & Grounded Q&A"
    )
    parser.add_argument(
        "-d", "--docs-dir", default=str(default_docs), help="Directory containing .txt files."
    )
    parser.add_argument(
        "-q", "--question", default=None, help="Single question to answer (omit for interactive loop)."
    )
    parser.add_argument(
        "-s",
        "--split-mode",
        choices=("paragraphs", "lines"),
        default="paragraphs",
        help="How to split documents into searchable chunks.",
    )
    parser.add_argument(
        "-r",
        "--method",
        choices=("hybrid", "tfidf", "keyword"),
        default="hybrid",
        help="Paragraph retrieval method (default: hybrid).",
    )
    parser.add_argument(
        "-k", "--top-k", type=int, default=3, help="Maximum matching passages to pass to LLM."
    )
    parser.add_argument(
        "-p",
        "--provider",
        choices=("auto", "openai", "huggingface", "local"),
        default="auto",
        help="LLM provider (default: auto-detect key, else local context extractor).",
    )
    parser.add_argument("-m", "--model", default=None, help="Optional model override.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point supporting single-question and interactive Q&A loop."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        chunks = load_documents(args.docs_dir, split_mode=args.split_mode)
        doc_count = len({c.doc_name for c in chunks})
        print(
            f"Loaded {len(chunks)} {args.split_mode} from {doc_count} .txt document(s) "
            f"in '{args.docs_dir}'."
        )

        if args.question:
            result = answer_question(
                question=args.question,
                chunks=chunks,
                top_k=args.top_k,
                method=args.method,
                provider=args.provider,
                model=args.model,
            )
            print("\n" + format_qa_output(result))
            return 0

        print("Interactive Document Q&A ready. Type 'exit' or 'quit' to stop.\n")
        while True:
            try:
                question = input("Ask a question: ").strip()
            except EOFError:
                break
            if not question:
                continue
            if question.lower() in {"exit", "quit", "q"}:
                print("Goodbye!")
                break
            result = answer_question(
                question=question,
                chunks=chunks,
                top_k=args.top_k,
                method=args.method,
                provider=args.provider,
                model=args.model,
            )
            print("\n" + format_qa_output(result) + "\n")
        return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
