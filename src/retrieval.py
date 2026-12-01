"""Retrieval: cut the corpus into chunks, index them with BM25, search

How it works::
    INDEXING   corpus files -> chunks (file + character range)
                            -> words of each chunk -> BM25 index on disk
    SEARCHING  question -> words -> BM25 scores -> best chunks
"""

import os
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Sequence, Tuple

import bm25s
import Stemmer
from pydantic import ValidationError
from tqdm import tqdm

from .models import (
    AnsweredQuestion,
    IndexMetadata,
    MinimalSearchResults,
    MinimalSource,
    RagError,
    UnansweredQuestion,
)

# Files written into the index directory (data/processed/).
METADATA_FILE = "chunks.json"
BM25_PARAMS_FILE = "params.index.json"  # written by bm25s itself

# Every question is about Python code or Markdown / text documentation.
# JSON configs, CUDA kernels and images would only add noise.
EXTENSIONS_TO_INDEX = (".py", ".md", ".txt")

# The file path is a strong hint ("docs/features/lora.md",
# "nixl_connector.py"), so its words are repeated this many times in
# front of every chunk of the file before indexing.
PATH_WORDS_REPEAT = 3

ENGLISH_STEMMER = Stemmer.Stemmer("english")


def create_text_splitter(is_python_file: bool, max_chunk_size: int) -> Any:
    """Create LangChain's splitter for Python or for Markdown

    The splitter has a list of separators, from the biggest unit to the
    smallest. It cuts on the first one, and only cuts a piece again with
    the next separator if the piece is still longer than max_chunk_size:
    """
    from langchain_text_splitters import Language, RecursiveCharacterTextSplitter

    return RecursiveCharacterTextSplitter.from_language(
        Language.PYTHON if is_python_file else Language.MARKDOWN,
        chunk_size=max_chunk_size,
        chunk_overlap=0,  # overlapping chunks would compete in top-k
        add_start_index=True,  # remember where each chunk starts
    )


def split_into_chunks(file_path: str, text: str, max_chunk_size: int) -> List[Tuple[int, int]]:
    """Cut a file into chunks and return their character ranges"""
    splitter = create_text_splitter(file_path.endswith(".py"), max_chunk_size)
    ranges: List[Tuple[int, int]] = []
    for piece in splitter.create_documents([text]):
        start = int(piece.metadata["start_index"])
        if start >= 0:  # -1 means LangChain could not locate the piece
            ranges.append((start, start + len(piece.page_content)))
    return ranges


def tokenize(texts: Sequence[str], show_progress: bool = False) -> List[List[str]]:
    """Turn each text into a list of words that BM25 can compare
    Steps: lower-case, split into words, remove common English words
    ("the", "of", ...), reduce each word to its stem
    ("loading" -> "load", "adapters" -> "adapt").
    """
    words: List[List[str]] = bm25s.tokenize(
        list(texts),
        lower=True,
        stopwords="en",
        stemmer=ENGLISH_STEMMER,
        return_ids=False,
        show_progress=show_progress,
    )
    return words


class BM25Index:
    """The BM25 index (from the bm25s library) with the methods we need"""

    def __init__(self, bm25_model: bm25s.BM25) -> None:
        """Wrap a bm25s model that is already built or loaded"""
        self.bm25_model = bm25_model

    def chunk_count(self) -> int:
        """How many chunks are in the index"""
        return int(self.bm25_model.scores["num_docs"])

    def find_best_chunks(self, question: str, count: int) -> List[Tuple[int, float]]:
        """Return the best ``count`` chunks as ``(chunk number, score)``"""
        question_words = tokenize([question])[0]
        count = min(count, self.chunk_count())
        if not question_words or count <= 0:
            return []
        chunk_numbers, scores = self.bm25_model.retrieve(
            [question_words], k=count, show_progress=False
        )
        return [
            (int(number), float(score))
            for number, score in zip(chunk_numbers[0], scores[0])
            if score > 0
        ]

    def save(self, directory: Path) -> None:
        """Save the index files into ``directory``"""
        directory.mkdir(parents=True, exist_ok=True)
        self.bm25_model.save(str(directory))


def build_bm25_index(
    chunks_words: Sequence[List[str]], k1: float = 1.2, b: float = 0.75
) -> BM25Index:
    """Build the index from the words of every chunk

    bm25s computes the score of every (chunk, word) pair now, once,
    so that a search later only has to add a few numbers
    """
    bm25_model = bm25s.BM25(k1=k1, b=b, method="lucene")
    bm25_model.index(list(chunks_words), show_progress=True)
    return BM25Index(bm25_model)


def load_bm25_index(directory: Path) -> BM25Index:
    """Load an index saved with ``BM25Index.save``"""
    return BM25Index(bm25s.BM25.load(str(directory)))


def path_relative_to_project(path: Path) -> str:
    """Write a path the way the grader expects it"""
    try:
        relative = os.path.relpath(path, Path.cwd())
    except ValueError:
        relative = str(path)
    if relative.startswith(".."):
        relative = str(path)
    return Path(relative).as_posix()


def find_files_to_index(corpus_dir: Path) -> Iterator[Path]:
    """Yield every Python / Markdown / text file of the corpus, sorted"""
    for path in sorted(corpus_dir.rglob("*")):
        if path.is_file() and path.name.lower().endswith(EXTENSIONS_TO_INDEX):
            yield path


def read_text_file(path: Path) -> str | None:
    """Return the file content, or None if it is not readable UTF-8 text"""
    try:
        with open(path, encoding="utf-8", newline="") as file:
            return file.read()
    except (OSError, UnicodeDecodeError):
        return None


def build_and_save_index(
    corpus_dir: str, index_dir: str, max_chunk_size: int, k1: float = 1.2, b: float = 0.6
) -> IndexMetadata:
    """Cut every corpus file into chunks, build BM25, save everything"""
    corpus = Path(corpus_dir)
    if not corpus.is_dir():
        raise RagError(f"Corpus directory not found: {corpus_dir}")
    start_time = time.perf_counter()

    files = list(find_files_to_index(corpus))
    chunks: List[MinimalSource] = []
    chunk_texts: List[str] = []  # what BM25 reads for each chunk
    for path in tqdm(files, desc="Chunking", unit="file"):
        content = read_text_file(path)
        if content is None:
            continue
        file_path = path_relative_to_project(path)
        path_words = (file_path.replace("/", " ") + " ") * PATH_WORDS_REPEAT
        for start, end in split_into_chunks(file_path, content, max_chunk_size):
            chunk = MinimalSource(
                file_path=file_path, first_character_index=start, last_character_index=end
            )
            chunks.append(chunk)
            chunk_texts.append(path_words + content[start:end])
    if not chunks:
        raise RagError(f"No indexable files found under {corpus_dir}")

    index = build_bm25_index(tokenize(chunk_texts, show_progress=True), k1=k1, b=b)
    output_dir = Path(index_dir)
    index.save(output_dir)
    metadata = IndexMetadata(max_chunk_size=max_chunk_size, k1=k1, b=b, chunks=chunks)
    (output_dir / METADATA_FILE).write_text(metadata.model_dump_json(), encoding="utf-8")

    seconds = time.perf_counter() - start_time
    print(
        f"Ingestion complete! Indexed {len(chunks)} chunks from {len(files)} files "
        f"under {output_dir.as_posix()}/ in {seconds:.1f}s"
    )
    return metadata


class Retriever:
    """Loads the saved index once, then answers many searches quickly"""

    def __init__(self, index_dir: str) -> None:
        """Load the BM25 index and the chunk list from ``index_dir``"""
        directory = Path(index_dir)
        metadata_path = directory / METADATA_FILE
        if not (metadata_path.is_file() and (directory / BM25_PARAMS_FILE).is_file()):
            message = f"No index found in {index_dir}. Run `uv run python -m src index` first."
            raise RagError(message)
        try:
            metadata_json = metadata_path.read_text(encoding="utf-8")
            self.metadata = IndexMetadata.model_validate_json(metadata_json)
            self.index = load_bm25_index(directory)
            same_size = self.index.chunk_count() == len(self.metadata.chunks)
        except (OSError, ValueError, TypeError, KeyError, ValidationError) as error:
            message = f"Index in {index_dir} is unreadable ({error}). Re-run the index command."
            raise RagError(message) from error
        if not same_size:
            raise RagError("Index and chunk list do not match: re-index.")

    def search(self, question: str, k: int) -> List[MinimalSource]:
        """Return the ``k`` sources that best match ``question``"""
        best = self.index.find_best_chunks(question, k)
        return [self.metadata.chunks[number] for number, _score in best]

    def search_questions(
        self, questions: List[UnansweredQuestion], k: int
    ) -> List[MinimalSearchResults]:
        """Search every question of a dataset (with a progress bar)"""
        results: List[MinimalSearchResults] = []
        for question in tqdm(questions, desc="Searching", unit="question"):
            sources = self.search(question.question, k)
            result = MinimalSearchResults(
                question_id=question.question_id,
                question=question.question,
                retrieved_sources=sources,
            )
            results.append(result)
        return results


def compute_iou(a: MinimalSource, b: MinimalSource) -> float:
    """Intersection over union of two character ranges

    Example: [1000, 1500] and [800, 2600] overlap on 500 characters and
    together cover 1800 characters, so IoU = 500 / 1800 = 0.28
    Two ranges in different files have an IoU of 0
    """
    if a.file_path != b.file_path:
        return 0.0
    overlap = min(a.last_character_index, b.last_character_index) - max(
        a.first_character_index, b.first_character_index
    )
    covered = max(a.last_character_index, b.last_character_index) - min(
        a.first_character_index, b.first_character_index
    )
    if overlap <= 0 or covered <= 0:
        return 0.0
    return overlap / covered


def recall_at_k(
    found: Sequence[MinimalSource], expected: Sequence[MinimalSource], k: int, min_iou: float = 0.05
) -> float:
    """Share of the expected sources that appear in our top ``k`` results
    An expected source counts as found when one of our first ``k``
    results is in the same file and overlaps it with IoU >= ``min_iou``
    """
    if not expected:
        return 0.0
    top_k = list(found)[:k]
    found_count = 0
    for expected_source in expected:
        if any(compute_iou(expected_source, result) >= min_iou for result in top_k):
            found_count += 1
    return found_count / len(expected)


def average_recall(
    results: List[MinimalSearchResults],
    ground_truth: List[AnsweredQuestion],
    k_values: Sequence[int] = (1, 3, 5, 10),
) -> Dict[int, float]:
    """Average recall@k over all questions, for each k in ``k_values``"""
    found_by_question = {result.question_id: result.retrieved_sources for result in results}
    averages: Dict[int, float] = {}
    for k in k_values:
        total = 0.0
        for question in ground_truth:
            found = found_by_question.get(question.question_id, [])
            total += recall_at_k(found, question.sources, k)
        averages[k] = total / max(len(ground_truth), 1)
    return averages
