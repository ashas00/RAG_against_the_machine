"""Data layer: the pydantic models, JSON file helpers and our error type

The question / answer / search-result models are copied from the subject
``IndexMetadata`` is our own model: it describes the saved index
"""

import uuid
from pathlib import Path
from typing import Any, List

from pydantic import BaseModel, Field, ValidationError


class RagError(Exception):
    """An expected problem (missing file, bad JSON, no index, ...)

    The CLI prints its message as one clean ``Error: ...`` line
    """


class MinimalSource(BaseModel):
    """A piece of a corpus file: ``file_path[first:last]``"""

    file_path: str
    first_character_index: int = Field(ge=0)
    last_character_index: int = Field(ge=0)

    def model_post_init(self, context: Any, /) -> None:
        """Called by pydantic after the field checks: refuse a range that ends before it starts"""
        if self.last_character_index < self.first_character_index:
            raise ValueError("last_character_index must be >= first_character_index")


class UnansweredQuestion(BaseModel):
    """A question without its expected answer"""

    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    """A question with its expected sources and answer (ground truth)"""

    sources: List[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    """A dataset file: a list of questions"""

    rag_questions: List[AnsweredQuestion | UnansweredQuestion]


class MinimalSearchResults(BaseModel):
    """The sources we found for one question"""

    question_id: str
    question: str
    retrieved_sources: List[MinimalSource]


class MinimalAnswer(MinimalSearchResults):
    """The sources we found for one question, plus our answer"""

    answer: str


class StudentSearchResults(BaseModel):
    """Output file of ``search_dataset``"""

    search_results: List[MinimalSearchResults]
    k: int


class StudentSearchResultsAndAnswer(BaseModel):
    """Output file of ``answer_dataset``"""

    search_results: List[MinimalAnswer]
    k: int


class IndexMetadata(BaseModel):
    """Everything saved next to the BM25 index, in ``chunks.json``

    ``chunks[n]`` is chunk number ``n`` of the BM25 index: when BM25 says
    "chunk 42 is the best match", ``chunks[42]`` tells us which file and
    which characters that is
    """

    max_chunk_size: int
    k1: float
    b: float
    chunks: List[MinimalSource]


def load_json_file(path: str | Path, model_class: type[BaseModel]) -> Any:
    """Read a JSON file and check it has the shape of ``model_class``"""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise RagError(f"Cannot read {path}: {error}") from error
    try:
        return model_class.model_validate_json(text)
    except ValidationError as error:
        problem = error.errors()[0]
        location = ".".join(str(part) for part in problem.get("loc", ()))
        message = f"{path} is not a valid {model_class.__name__}: {problem.get('msg')}"
        if location:
            message += f" (at '{location}')"
        raise RagError(message) from error


def save_json_file(data: BaseModel, directory: str, filename: str) -> Path:
    """Write ``data`` as indented JSON to ``directory/filename``"""
    output_path = Path(directory) / filename
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(data.model_dump_json(indent=2), encoding="utf-8")
    except OSError as error:
        raise RagError(f"Cannot write into {directory}: {error}") from error
    return output_path
