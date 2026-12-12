# TXON_02 — Text Keyword Search & Document Q&A

A Document Question-Answering Python script that loads local `.txt` files, splits them into paragraphs or lines, locates the most relevant passages using **TF-IDF similarity** (`scikit-learn`) and/or **keyword matching**, and passes only the matched context into an LLM prompt to answer user questions strictly from the source text.

## Features

- **Document Loader & Chunker**: Reads all `.txt` documents from `documents/` and splits by paragraphs or lines (`--split-mode paragraphs|lines`).
- **Multiple Search Strategies**: Supports `hybrid` (TF-IDF + keyword overlap), `tfidf` (`TfidfVectorizer` + cosine similarity), and `keyword` matching.
- **Strictly Context-Grounded Prompting**: Enforces source citation (`[filename.txt]`) and explicitly declines to answer when evidence is absent (`"I cannot find the answer in the provided documents."`).
- **Dual LLM Support + Local Fallback**: Connects to OpenAI (`gpt-4o-mini`) or Hugging Face Inference API (`Qwen/Qwen2.5-7B-Instruct`), plus an offline context-extractive mode.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env  # Add OPENAI_API_KEY or HF_TOKEN (optional)
```

## Usage

### Interactive Q&A Session
```bash
python doc_qa.py
```

### Single Question Mode
```bash
python doc_qa.py --question "What encryption standard protects uploaded documents?"
python doc_qa.py --question "What is the API rate limit?" --method tfidf
python doc_qa.py --question "When are production deployments scheduled?" --split-mode lines --method keyword
```

## Sample Documents Included (`documents/`)

- `01_company_overview.txt` — NovaPulse AI Labs overview & support hours
- `02_engineering_handbook.txt` — Python standards, API rate limits, deployment schedule
- `03_security_privacy_policy.txt` — TLS 1.3, AES-256, log retention, incident SLA
- `04_internship_faq.txt` — TXON repo naming & LinkedIn showcase rules

## Running Tests

```bash
python -m unittest discover -s tests -v
```
