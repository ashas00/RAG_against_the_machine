*This project has been created as part of the 42 curriculum by olprymas.*

# RAG against the machine

## Description

A **Retrieval-Augmented Generation** system that answers questions about the
[vLLM](https://github.com/vllm-project/vllm) 0.10.1 code base.

A language model only knows what it saw during training. Instead of
retraining it, RAG lets it *look things up* at answer time:

1. **Index** – the vLLM repository is split into chunks (Python code and
   Markdown docs are cut differently, with LangChain's splitters) and stored
   in a BM25 index (bm25s).
2. **Retrieve** – a question is tokenized the same way and the top-k most
   relevant chunks are returned as `(file_path, first_character_index,
   last_character_index)` source locations.
3. **Augment** – the text of those chunks is placed in the prompt, within
   the model's token budget.
4. **Generate** – `Qwen/Qwen3-0.6B` writes an answer grounded in that
   context.

Retrieval quality is measured with **recall@k**: a reference source is found
if one of the top-k results is in the same file and overlaps it with an IoU
of at least 0.05.

## Instructions

### Requirements

- Linux or macOS, Python ≥ 3.10
- [uv](https://docs.astral.sh/uv/) (`curl -LsSf https://astral.sh/uv/install.sh | sh`)
- about 3 GB of free disk space: PyTorch (CPU build, ~200 MB) and the
  Qwen3-0.6B weights (~1.2 GB, downloaded on the first `answer`)
- no GPU needed, everything runs on CPU

### 1. Install the dependencies

```bash
make install
```

`make install` runs `uv sync`: it creates `.venv/` and installs the exact
versions from `uv.lock`. PyTorch comes from the CPU-only index
(`[tool.uv.sources]` in `pyproject.toml`).

On 42 campus machines the home directory is small. Before the first
`answer`, store the model cache in `sgoinfre` (add the line to `~/.zshrc`
to keep it):

```bash
export HF_HOME=/sgoinfre/$USER/hf_cache
```

### 2. Put the data in place

The corpus, the datasets and the moulinette come with the subject and are
not committed (see `.gitignore`). From the repository root, with the
three archives next to it:

```bash
mkdir -p data/raw data/datasets
unzip -q vllm-0.10.1.zip -d data/raw
unzip -q datasets_public.zip -d /tmp/rag_datasets
cp -r /tmp/rag_datasets/datasets_public/public/* data/datasets/
unzip -q moulinette.zip -d moulinette_bin
cp moulinette_bin/moulinette-ubuntu ./moulinette
chmod +x moulinette
```

On Fedora, copy `moulinette-fedora` instead (`grep ^ID= /etc/os-release`
tells which one you need). Expected layout:

```
data/raw/vllm-0.10.1/...                       the vLLM repository (corpus)
data/datasets/UnansweredQuestions/dataset_docs_public.json
data/datasets/UnansweredQuestions/dataset_code_public.json
data/datasets/AnsweredQuestions/dataset_docs_public.json
data/datasets/AnsweredQuestions/dataset_code_public.json
moulinette                                     grader binary
```

## Example usage

### Full pipeline (what the evaluation scripts run)

1. Build the index from `data/raw/` into `data/processed/` (~3 s):

```bash
uv run python -m src index --max_chunk_size 2000
```

2. Search every question of both datasets (~1 s each). Results are saved
   under `data/output/search_results/UnansweredQuestions/` with the
   dataset's file name:

```bash
uv run python -m src search_dataset --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json --k 10 --save_directory data/output/search_results/UnansweredQuestions
uv run python -m src search_dataset --dataset_path data/datasets/UnansweredQuestions/dataset_code_public.json --k 10 --save_directory data/output/search_results/UnansweredQuestions
```

3. Score them with the moulinette (our results first, the ground truth
   second). `--threshold` prints PASS or FAIL for recall@5:

```bash
./moulinette evaluate_student_search_results data/output/search_results/UnansweredQuestions/dataset_docs_public.json data/datasets/AnsweredQuestions/dataset_docs_public.json --k 10 --max_context_length 2000 --threshold 0.8
./moulinette evaluate_student_search_results data/output/search_results/UnansweredQuestions/dataset_code_public.json data/datasets/AnsweredQuestions/dataset_code_public.json --k 10 --max_context_length 2000 --threshold 0.5
```

4. Generate answers with Qwen3-0.6B (CPU, roughly 10–20 s per question):

```bash
uv run python -m src answer_dataset --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json --save_directory data/output/search_results_and_answer/UnansweredQuestions
```

### Single question

```bash
uv run python -m src search "How to configure the OpenAI server?" --k 5
uv run python -m src answer "How do I load a LoRA adapter at runtime?" --k 5
```

### Our own recall@k (same metric as the moulinette)

```bash
uv run python -m src evaluate --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json
```

### Exam
```bash
./exams/scripts/exam_retrieval.sh --student-path . --moulinette-path ./moulinette
./exams/scripts/exam_edge_cases.sh --student-path .
./exams/scripts/exam_answer.sh --student-path . --moulinette-path ./moulinette --questions "What CLI command is used for benchmarking latency in vLLM?,What Python versions are supported for vLLM CPU installation?,What framework can be used to run and scale vLLM to multiple service replicas on clouds and Kubernetes?"
```

### Commands and options

| Command | Required | Optional (default) |
|---|---|---|
| `index` | — | `--max_chunk_size` (2000, range 100–2000), `--raw_dir` (`data/raw`) |
| `search QUERY` | the question | `--k` (10) |
| `search_dataset` | `--dataset_path` | `--save_directory` (`data/output/search_results`), `--k` (10) |
| `answer QUERY` | the question | `--k` (5), `--model_name` (`Qwen/Qwen3-0.6B`), `--max_context_tokens` (3000) |
| `answer_dataset` | `--student_search_results_path` | `--save_directory` (`data/output/search_results_and_answer`), `--model_name`, `--max_context_tokens` |
| `evaluate` | `--student_search_results_path`, `--dataset_path` | `--k` (10) |
| `serve` (bonus) | — | `--host` (`127.0.0.1`), `--port` (8000) |

Every command also accepts `--processed_dir` (index directory, default
`data/processed`). `uv run python -m src <command> --help` shows the help of
a command.

Degenerate inputs (empty query, `k=0`, negative or non-numeric `k`, missing
files, malformed JSON, wrong JSON shape, missing or damaged index, chunk size
above 2000) print one `Error: ...` line and exit with code 1, never a
traceback. A nonsensical query prints `No relevant source found for this
query.`

### Makefile

| Rule | What it does |
|---|---|
| `make install` | `uv sync` |
| `make run ARGS="search 'lora adapter' --k 5"` | runs `python -m src` with `ARGS` |
| `make debug ARGS="..."` | the same under `pdb` |
| `make lint` | `flake8 .` + `mypy .` with the flags of the subject |
| `make lint-strict` | `flake8 .` + `mypy . --strict` |
| `make clean` | removes `__pycache__`, `.mypy_cache`, `.pytest_cache` |
| `make index` | `index --max_chunk_size 2000` |
| `make serve` | starts the HTTP API (bonus) on `http://127.0.0.1:8000` |

Code style: flake8 with `max-line-length = 100` (set in `.flake8`, which
flake8 reads automatically), mypy with the flags required by the subject.

## System architecture

```
src/
├── __init__.py
├── __main__.py   entry point + CLI: Fire commands, small check_* helpers
│                 for the arguments, clean error messages
├── models.py     data layer: pydantic v2 models (subject + IndexMetadata),
│                 JSON load/save, RagError
├── retrieval.py  chunking (LangChain), tokenization + BM25 (bm25s),
│                 indexing, search, recall@k
├── generation.py context building + Qwen3-0.6B (transformers pipeline),
│                 answer cache (bonus)
└── api.py        local HTTP API with FastAPI (bonus)
```

Data flow:

```
data/raw ──chunking──► spans list ──tokenize──► BM25 weights
                                                   │  (data/processed/)
question ──tokenize──► sparse column sum ──top-k──► MinimalSource list
                                                   │
                         read spans from disk ◄────┘
                                │
                     prompt (≤ 3000 tokens of context)
                                │
                       Qwen3-0.6B ──► answer (JSON)
```

`data/processed/` contains the bm25s index (`params.index.json`,
`vocab.index.json` and the sparse matrix as `*.csc.index.npy`) and
`chunks.json` (every chunk's file path and character range, plus the
BM25 parameters). Chunk number `n` in `chunks.json` is chunk number `n` of
the BM25 index. `answer_cache.json` holds the cached answers (bonus).

## Chunking strategy

Both strategies use LangChain's
`RecursiveCharacterTextSplitter.from_language(...)` with
`chunk_size = --max_chunk_size` (default 2000, never more: the grader rejects
longer sources) and `chunk_overlap = 0`. The splitter tries a list of
separators in order and only falls back to the next one when a piece is
still too long, so chunks follow the structure of the file:

| Strategy | Separators, in order |
|---|---|
| **Python** (`.py`) | `\nclass `, `\ndef `, `\n\tdef ` → blank line → newline → space → character |
| **Markdown / text** (`.md`, `.txt`) | headers `#` … `######` → code fences → horizontal rules → blank line → newline → space → character |

`add_start_index=True` makes every piece remember where it starts in the
original file, which gives the `[start, end)` character range the grader
needs. Files are read as UTF-8 with `newline=""` (no newline translation),
so the offsets point at the real file content. Overlap is 0 because
overlapping chunks would compete for the same top-k slots.

## Retrieval method

**BM25** (Okapi, Lucene variant) through the
[bm25s](https://github.com/xhluca/bm25s) library:

```
score(d, q) = Σ_t∈q idf(t) · tf(t,d)·(k1+1) / (tf(t,d) + k1·(1 − b + b·|d|/avgdl))
idf(t)      = ln(1 + (N − df(t) + 0.5) / (df(t) + 0.5))
```

with `k1 = 1.2`, `b = 0.6`. The per-(chunk, term) weight does not depend on
the query, so bm25s computes it once at indexing time and stores it in a
sparse matrix; a query is a sum of a few columns plus a top-k selection
(well under 1 ms/question). Results with a score of 0 are dropped.

**Tokenization** (`bm25s.tokenize`, same function for chunks and questions):
lower-case, split into words, remove English stop words, stem with the
Snowball stemmer from PyStemmer (`adapters` → `adapt`).

**Path boost**: the words of the file path (`docs features lora.md`,
`vllm lora models.py`) are added 3 times in front of every chunk before
tokenization. File names are a very strong signal for this corpus.

## Performance analysis

Measured with the provided moulinette on the public datasets
(`--k 10 --max_context_length 2000`, chunk size 2000):

| Dataset | Recall@1 | Recall@3 | Recall@5 | Recall@10 | Required @5 |
|---------|---------:|---------:|---------:|----------:|------------:|
| docs (100 q) | 0.640 | 0.780 | **0.820** | 0.880 | 0.80 |
| code (99 q)  | 0.394 | 0.586 | **0.657** | 0.697 | 0.50 |

Timings (2-core cloud VM): indexing ≈ 3 s for 1969 files / 14 501 chunks
(limit 5 min); searching 199 questions ≈ 1 s including index loading
(limit 90 s for 200).

Effect of the chunk size (recall@5, docs / code):

| `--max_chunk_size` | chunks | docs | code |
|---|---:|---:|---:|
| 2000 | 14 501 | 0.82 | 0.66 |
| 1500 | 19 305 | 0.82 | 0.68 |
| 1000 | 29 298 | 0.83 | 0.64 |
| 500  | 58 952 | 0.78 | 0.64 |

Other ablations at size 2000: without the path boost, code recall@5 drops
from 0.66 to 0.55; `b = 0.75` gives 0.83 / 0.64 instead of 0.82 / 0.66.

Generation runs on CPU: expect roughly 10–20 s per question with Qwen3-0.6B
and a 3000-token context; `--max_context_tokens 1500` roughly halves it.

## Bonus features

Two of the five bonuses are implemented: **caching** and a **local HTTP
API**. Both are separate from the graded retrieval path: `index`, `search`
and `search_dataset` are unchanged, so the moulinette results stay exactly
the same (checked byte by byte).

### Caching (index and answers)

- **Index**: built once by `index` and saved in `data/processed/`; every
  later command only loads it (≈ 0.3 s) instead of re-reading and
  re-chunking the 1969 corpus files.
- **Answers**: every generated answer is saved in
  `data/processed/answer_cache.json`. The key is a SHA-256 fingerprint of
  everything that decides the answer: model name, token limits, question
  and the exact retrieved sources. Same key → the saved answer is returned
  and **the model is not even loaded**; a different question, `k`, model or
  index gives a different key, so a stale answer is never reused.
- The cache is written after every new answer, so a long `answer_dataset`
  run stopped halfway keeps what it already generated.
- The CLI and the HTTP API share the same cache file. Delete the file to
  empty the cache.

Demonstration:

```bash
uv run python -m src answer "How do I load a LoRA adapter at runtime?" --k 5
uv run python -m src answer "How do I load a LoRA adapter at runtime?" --k 5
```

The second run prints `Answer (from cache):`. Measured: an uncached answer
takes 10–20 s with Qwen3-0.6B on CPU (model loading + generation); the
cached one returns in about 0.3 s, which is just the program start and the
index loading. `answer_dataset` prints how many answers came from the cache
(`Processed 100 of 100 questions (100 answered from cache)` on a second run).

### Local HTTP API

```bash
uv run python -m src serve --port 8000
```

| Route | Parameters | Returns |
|---|---|---|
| `GET /health` | — | `{"status": "ok"}` |
| `GET /search` | `query` (non-empty), `k` (1–1000, default 10) | `MinimalSearchResults` JSON |
| `GET /answer` | `query` (non-empty), `k` (1–1000, default 5) | `MinimalAnswer` JSON |
| `GET /docs` | — | interactive documentation generated by FastAPI |

```bash
curl "http://127.0.0.1:8000/search?query=load%20lora%20adapter&k=2"
curl "http://127.0.0.1:8000/answer?query=How%20do%20I%20load%20a%20LoRA%20adapter&k=5"
```

- The index is loaded once when the server starts; the model is loaded on
  the first `/answer` and then reused for every request.
- Wrong parameters (`k=0`, empty `query`) get HTTP 422 with a clear
  message; a model that cannot be loaded gets HTTP 500 with the reason.
- A lock makes the model answer one request at a time (CPU generation is
  not meant to run in parallel).
- Routes are registered with `app.add_api_route(...)`, keeping the project
  free of decorators.

## Design decisions

- **BM25 instead of TF-IDF**: saturating term frequency and length
  normalisation suit chunks of very different sizes.
- **Libraries instead of hand-written code** (the subject allows any
  library): LangChain splitters for chunking, bm25s for tokenization and
  BM25, `transformers.pipeline` for generation. A hand-written BM25 gave
  exactly the same recall, so bm25s costs nothing; the trade-off of the
  library chunker / tokenizer is shown in the table above.
- **Character ranges, not text, in the index**: `chunks.json` stores only
  spans; the text is re-read from disk when needed (answer generation).
- **Lazy imports**: `transformers` is only imported when the model is really
  needed, so indexing, searching and cached answers start instantly; LangChain
  is only imported by the chunker and FastAPI only by `serve`.
- **Prompt strategy**: system rules (only use the context, quote exact names,
  admit missing information), numbered sources with their path, as many
  whole sources as fit in 3000 tokens, Qwen3 chat template with
  `enable_thinking=False`, greedy decoding with a mild repetition penalty —
  deterministic and fast on CPU. The model only writes the answer text; the
  JSON is built by pydantic, so it is always valid.
- **CPU-only PyTorch** from the PyTorch index (`[tool.uv.sources]`): a few
  hundred MB instead of several GB of CUDA libraries.
- **Pydantic v2** for every file that is read or written: input files
  (`model_validate_json`) and output files (`model_dump_json`).
- **No decorators**: plain functions and methods only. Each command starts
  with explicit checks of its arguments (`check_number`, `check_question`,
  `check_file`, `check_text`), which raise `RagError`; all errors are
  caught in one place, around `fire.Fire(...)` in `main()`.

## Challenges faced

- *Questions vs code vocabulary*: questions paraphrase, code uses
  identifiers. A generic tokenizer keeps `snake_case` names whole; the path
  boost recovers part of the gap (code recall@5 0.55 → 0.66).
- *IoU on tiny reference spans*: a 55-char reference inside a 2000-char chunk
  has IoU < 0.05 even when the right place is found; this is why recall@1 is
  much lower than recall@10.
- *Exact paths*: the grader compares `file_path` verbatim, so paths are
  stored relative to the project root with `/` separators.
- *Exact offsets*: LangChain strips whitespace around pieces; the end offset
  is computed as `start_index + len(piece)`, and a unit test checks that
  every span points at the real text.
- *Robust CLI with Fire*: Fire converts `42` to an int, `--k` alone to
  `True`, `--k 2.5` to a float. `check_number` refuses `True` and floats
  instead of silently treating them as 1 or 2, `check_question` turns the
  int back into text, and every error is caught in `main()` so it becomes
  one clean line.

## Resources

- S. Robertson, H. Zaragoza — *The Probabilistic Relevance Framework: BM25
  and Beyond* (2009).
- Manning, Raghavan, Schütze — *Introduction to Information Retrieval*,
  ch. 6 (tf-idf) and 11 (BM25). https://nlp.stanford.edu/IR-book/
- LangChain text splitters: https://python.langchain.com/docs/concepts/text_splitters/
- bm25s: https://github.com/xhluca/bm25s
- Hugging Face `pipeline`: https://huggingface.co/docs/transformers/main_classes/pipelines
- FastAPI: https://fastapi.tiangolo.com/
- Python Fire: https://github.com/google/python-fire
- Pydantic v2: https://docs.pydantic.dev/latest/
- uv: https://docs.astral.sh/uv/

### Use of AI

AI was used as:

- drafting this README according to the subject requirements.
