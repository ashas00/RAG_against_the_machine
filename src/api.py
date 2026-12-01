"""Local HTTP API (bonus): search the index and answer questions over HTTP

Start it with ``uv run python -m src serve``, then for example::
    curl "http://127.0.0.1:8000/search?query=load%20lora%20adapter&k=5"
    curl "http://127.0.0.1:8000/answer?query=How%20do%20I%20load%20a%20LoRA%20adapter&k=5"

Interactive documentation of every route: http://127.0.0.1:8000/docs

The index and the model are loaded once, when the server starts or on the
first ``/answer``, and then reused for every request. The routes are
registered with ``app.add_api_route(...)`` instead of ``@app.get``
"""

import threading
from pathlib import Path
from typing import Annotated, Dict

import uvicorn
from fastapi import FastAPI, HTTPException, Query

from .generation import ANSWER_CACHE_FILE, DEFAULT_MODEL, AnswerGenerator
from .models import MinimalAnswer, MinimalSearchResults, RagError
from .retrieval import Retriever

# Allowed values of the URL parameters (FastAPI answers 422 otherwise)
QueryText = Annotated[str, Query(min_length=1, description="The question")]
TopK = Annotated[int, Query(ge=1, le=1000, description="How many sources")]


def create_app(index_dir: str, model_name: str = DEFAULT_MODEL) -> FastAPI:
    """Build the web application around one loaded index"""
    retriever = Retriever(index_dir)
    cache_path = Path(index_dir) / ANSWER_CACHE_FILE
    generator = AnswerGenerator(model_name, cache_path=cache_path)
    model_lock = threading.Lock()  # the model answers one request at a time

    def health() -> Dict[str, str]:
        """Check that the server is running"""
        return {"status": "ok"}

    def search(query: QueryText, k: TopK = 10) -> MinimalSearchResults:
        """Return the k sources that best match the question"""
        sources = retriever.search(query, k)
        return MinimalSearchResults(question_id="http", question=query, retrieved_sources=sources)

    def answer(query: QueryText, k: TopK = 5) -> MinimalAnswer:
        """Find the sources and generate an answer with the model"""
        sources = retriever.search(query, k)
        try:
            with model_lock:
                text = generator.answer_question(query, sources)
        except RagError as error:  # the model cannot be loaded
            raise HTTPException(status_code=500, detail=str(error)) from error
        return MinimalAnswer(
            question_id="http", question=query, retrieved_sources=sources, answer=text
        )

    app = FastAPI(title="RAG against the machine", description="Search and answer over vLLM")
    app.add_api_route("/health", health, methods=["GET"])
    app.add_api_route("/search", search, methods=["GET"])
    app.add_api_route("/answer", answer, methods=["GET"])
    return app


def run_server(index_dir: str, host: str, port: int) -> None:
    """Load the index, then serve the API until Ctrl+C"""
    app = create_app(index_dir)
    print(f"API ready on http://{host}:{port}  (documentation: http://{host}:{port}/docs)")
    uvicorn.run(app, host=host, port=port, log_level="warning")
