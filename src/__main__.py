import sys
import time
from pathlib import Path
from typing import Any, List

import fire

from .generation import ANSWER_CACHE_FILE, AnswerGenerator
from .models import (
    AnsweredQuestion,
    MinimalSource,
    RagDataset,
    RagError,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
    load_json_file,
    save_json_file,
)
from .retrieval import Retriever, average_recall, build_and_save_index

DEFAULT_INDEX_DIR = "data/processed"
DEFAULT_MODEL = "Qwen/Qwen3-0.6B"
DEFAULT_SEARCH_OUTPUT_DIR = "data/output/search_results"
DEFAULT_ANSWER_OUTPUT_DIR = "data/output/search_results_and_answer"


def check_number(name: str, value: Any, low: int, high: int) -> int:
    """Return ``value`` if it is a whole number between low and high

    Fire turns "--k" alone into True and "--k 2.5" into 2.5: both are refused
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise RagError(f"{name} must be a whole number, got {value!r}")
    if not low <= value <= high:
        raise RagError(f"{name} must be between {low} and {high}, got {value}")
    return value


def check_question(value: Any) -> str:
    """Return the question as clean text, refuse an empty one

    Fire turns `search 12345` into the number 12345: it becomes "12345"
    """
    question = str(value).strip() if value is not None else ""
    if not question:
        raise RagError("The query is empty.")
    return question


def check_file(name: str, value: Any) -> Path:
    """Return the path if it points to an existing file"""
    path = Path(str(value))
    if not path.is_file():
        raise RagError(f"{name}: file not found: {value}")
    return path


def check_text(name: str, value: Any) -> str:
    """Return a required text argument (a directory name), refuse an empty one"""
    text = str(value).strip() if value is not None else ""
    if not text or isinstance(value, bool):
        raise RagError(f"{name} is missing")
    return text


def print_sources(sources: List[MinimalSource]) -> None:
    """Print each source as ``file_path [start:end]``"""
    for source in sources:
        start, end = source.first_character_index, source.last_character_index
        print(f"  {source.file_path} [{start}:{end}]")


class RagCLI:
    """RAG against the machine: index, search and answer over vLLM"""

    def __init__(self, processed_dir: str = DEFAULT_INDEX_DIR) -> None:
        """Create the CLI"""
        self.index_dir = str(processed_dir)

    def create_generator(self, model_name: str, max_context_tokens: int) -> AnswerGenerator:
        """The answer generator, with its answer cache in the index directory"""
        cache_path = Path(self.index_dir) / ANSWER_CACHE_FILE
        return AnswerGenerator(str(model_name), max_context_tokens, cache_path=cache_path)

    def index(self, max_chunk_size: int = 2000, raw_dir: str = "data/raw") -> None:
        """Cut the corpus into chunks and build the BM25 index"""
        max_chunk_size = check_number("max_chunk_size", max_chunk_size, 100, 2000)
        raw_dir = check_text("raw_dir", raw_dir)
        build_and_save_index(raw_dir, self.index_dir, max_chunk_size)

    def search(self, query: str, k: int = 10) -> None:
        """Print the k sources that best match one question"""
        query = check_question(query)
        k = check_number("k", k, 1, 1000)
        sources = Retriever(self.index_dir).search(query, k)
        if not sources:
            print("No relevant source found for this query.")
        print_sources(sources)

    def search_dataset(
        self, dataset_path: str, save_directory: str = DEFAULT_SEARCH_OUTPUT_DIR, k: int = 10
    ) -> None:
        """Search every question of a dataset and save the results"""
        dataset_file = check_file("dataset_path", dataset_path)
        save_directory = check_text("save_directory", save_directory)
        k = check_number("k", k, 1, 1000)

        dataset: RagDataset = load_json_file(dataset_file, RagDataset)
        questions = [q for q in dataset.rag_questions if q.question.strip()]
        skipped = len(dataset.rag_questions) - len(questions)
        if skipped:
            print(f"Skipped {skipped} empty question(s).")

        retriever = Retriever(self.index_dir)
        start_time = time.perf_counter()
        results = retriever.search_questions(questions, k)
        seconds = time.perf_counter() - start_time

        output = StudentSearchResults(search_results=results, k=k)
        saved_to = save_json_file(output, save_directory, dataset_file.name)
        print(f"Searched {len(results)} questions in {seconds:.2f}s")
        print(f"Saved student_search_results to {saved_to.as_posix()}")

    def answer(
        self,
        query: str,
        k: int = 5,
        model_name: str = DEFAULT_MODEL,
        max_context_tokens: int = 3000,
    ) -> None:
        """Find sources for one question and generate an answer"""
        query = check_question(query)
        k = check_number("k", k, 1, 1000)
        max_context_tokens = check_number("max_context_tokens", max_context_tokens, 200, 30000)

        sources = Retriever(self.index_dir).search(query, k)
        print("Sources:")
        print_sources(sources)
        generator = self.create_generator(model_name, max_context_tokens)
        answer = generator.answer_question(query, sources)
        print("\nAnswer (from cache):" if generator.cache_hits else "\nAnswer:")
        print(answer)

    def answer_dataset(
        self,
        student_search_results_path: str,
        save_directory: str = DEFAULT_ANSWER_OUTPUT_DIR,
        model_name: str = DEFAULT_MODEL,
        max_context_tokens: int = 3000,
    ) -> None:
        """Generate an answer for every question of a search results file"""
        results_path = check_file("student_search_results_path", student_search_results_path)
        save_directory = check_text("save_directory", save_directory)
        max_context_tokens = check_number("max_context_tokens", max_context_tokens, 200, 30000)

        search_output: StudentSearchResults = load_json_file(results_path, StudentSearchResults)
        total = len(search_output.search_results)
        print(f"Loaded {total} questions")

        generator = self.create_generator(model_name, max_context_tokens)
        answers = generator.answer_all(search_output.search_results)
        print(f"Processed {len(answers)} of {total} questions "
              f"({generator.cache_hits} answered from cache)")

        output = StudentSearchResultsAndAnswer(search_results=answers, k=search_output.k)
        saved_to = save_json_file(output, save_directory, results_path.name)
        print(f"Saved student_search_results_and_answer to {saved_to.as_posix()}")

    def evaluate(
        self, student_search_results_path: str, dataset_path: str, k: int = 10
    ) -> None:
        """Print recall@1, @3, @5 and @k against the expected answers"""
        results_path = check_file("student_search_results_path", student_search_results_path)
        dataset_file = check_file("dataset_path", dataset_path)
        k = check_number("k", k, 1, 1000)

        search_output: StudentSearchResults = load_json_file(results_path, StudentSearchResults)
        dataset: RagDataset = load_json_file(dataset_file, RagDataset)
        ground_truth = [q for q in dataset.rag_questions if isinstance(q, AnsweredQuestion)]
        if not ground_truth:
            message = "The dataset has no answered question: use an AnsweredQuestions file."
            raise RagError(message)

        k_values = sorted({value for value in (1, 3, 5, 10) if value <= k} | {k})
        recalls = average_recall(search_output.search_results, ground_truth, k_values)
        answered_ids = {r.question_id for r in search_output.search_results}

        print(f"Questions in ground truth: {len(ground_truth)}")
        print(f"Questions with student results: {len(answered_ids)}")
        print("=" * 40)
        print("  ".join(f"Recall@{value}: {recalls[value]:.3f}" for value in k_values))

    def serve(self, host: str = "127.0.0.1", port: int = 8000) -> None:
        """Start the local HTTP API (bonus): /search and /answer"""
        host = check_text("host", host)
        port = check_number("port", port, 1, 65535)
        from .api import run_server  # slow import, only here

        run_server(self.index_dir, host, port)


def main() -> None:
    """Run the command typed by the user; print every error as one clean line

    Fire turns the methods of ``RagCLI`` into commands. An error raised
    inside a command comes back here, so the user never sees a traceback
    """
    try:
        fire.Fire(RagCLI)
    except RagError as error:  # bad argument, missing file, no index...
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:  # Ctrl+C
        print("\nInterrupted.", file=sys.stderr)
        sys.exit(130)
    except Exception as error:  # anything else: still no traceback
        print(f"Unexpected error: {type(error).__name__}: {error}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
