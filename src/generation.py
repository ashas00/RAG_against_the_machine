"""Answer generation: give the found sources to Qwen3 and get an answer

Two steps:
1. Augment: put the text of the found sources into the prompt, as many
   as fit in the token budget.
2. Generate: Qwen3-0.6B reads the prompt and writes the answer.

Answers are cached on disk (bonus): the same question with the same
sources and settings is answered instantly the second time, without even
loading the model
"""

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

from tqdm import tqdm

from .models import MinimalAnswer, MinimalSearchResults, MinimalSource, RagError

DEFAULT_MODEL = "Qwen/Qwen3-0.6B"

# Saved in the index directory (data/processed/), next to the index
ANSWER_CACHE_FILE = "answer_cache.json"

# Rules given to the model before every question. They keep the answer
# grounded in the sources instead of the model's own (weak) memory
SYSTEM_PROMPT = """\
You are a precise assistant answering questions about the vLLM codebase and documentation.
Rules:
- Answer ONLY with information found in the provided context.
- Quote exact names (functions, classes, parameters, endpoints, commands, values) as they \
appear in the context.
- If the context does not contain the answer, say: "The retrieved sources do not contain this \
information."
- Answer in 1 to 5 sentences. Do not invent anything."""

ANSWER_WHEN_NO_SOURCE = (
    "No relevant source was retrieved for this question, so it cannot be answered from the "
    "indexed vLLM corpus."
)


def read_corpus_file(path: str) -> str:
    """Return a corpus file's content ("" if unreadable)"""
    try:
        with open(path, encoding="utf-8", newline="") as file:
            return file.read()
    except (OSError, UnicodeDecodeError):
        return ""


def get_source_text(source: MinimalSource) -> str:
    """Return the text a source points to: ``file[first:last]``"""
    content = read_corpus_file(source.file_path)
    start, end = source.first_character_index, source.last_character_index
    return content[start:end]


def read_answer_cache(cache_path: Path | None) -> Dict[str, str]:
    """Load the saved answers ({} if there is no cache file or it is broken)"""
    if cache_path is None or not cache_path.is_file():
        return {}
    try:
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(cache, dict):
        return {}
    return {str(key): str(value) for key, value in cache.items()}


class AnswerGenerator:
    """Qwen3 + prompt: turns a question and its sources into an answer"""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        max_context_tokens: int = 3000,
        max_answer_tokens: int = 256,
        cache_path: Path | None = None,
    ) -> None:
        """Prepare the generator; the model itself is loaded on first use"""
        self.model_name = model_name
        self.max_context_tokens = max_context_tokens
        self.max_answer_tokens = max_answer_tokens
        self.model: Any = None  # loaded by load_model() when really needed
        self.cache_path = cache_path
        self.cache = read_answer_cache(cache_path)
        self.cache_hits = 0

    def load_model(self) -> Any:
        """Load the model the first time it is needed, then reuse it"""
        if self.model is not None:
            return self.model
        try:
            from transformers import pipeline

            # The pipeline applies the chat template, tokenizes, runs the
            # model and decodes the answer for us.
            self.model = pipeline(
                "text-generation", model=self.model_name, dtype="float32", device="cpu"
            )
        except Exception as error:  # missing package, no network, bad id
            message = f"Could not load model '{self.model_name}': {error}"
            raise RagError(message) from error
        return self.model

    def count_tokens(self, text: str) -> int:
        """How many model tokens ``text`` takes"""
        token_ids = self.load_model().tokenizer.encode(text, add_special_tokens=False)
        return len(token_ids)

    def build_context(self, sources: List[MinimalSource]) -> str:
        """Join the text of the sources, best first, within the budget

        Every source is labelled with its number and file path, e.g.
        ``[1] data/raw/vllm-0.10.1/docs/features/lora.md``, so the model
        knows where each piece of information comes from
        """
        blocks: List[str] = []
        tokens_used = 0
        for number, source in enumerate(sources, start=1):
            text = get_source_text(source).strip()
            if not text:
                continue
            block = f"[{number}] {source.file_path}\n{text}\n"
            block_tokens = self.count_tokens(block)
            if tokens_used + block_tokens > self.max_context_tokens:
                break
            blocks.append(block)
            tokens_used += block_tokens
        return "\n".join(blocks)

    def build_chat_messages(self, question: str, context: str) -> List[Dict[str, str]]:
        """The conversation sent to the model: rules, then sources + question"""
        user_message = (
            f"Context:\n{context}\n\n"
            f"Question: {question}\n"
            "Answer using only the context above."
        )
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ]

    def cache_key(self, question: str, sources: List[MinimalSource]) -> str:
        """A short fingerprint of everything that decides the answer

        Same question + same sources + same settings = same answer, so the
        answer can be reused. If any of them changes, the key changes too
        """
        everything = {
            "model": self.model_name,
            "max_context_tokens": self.max_context_tokens,
            "max_answer_tokens": self.max_answer_tokens,
            "question": question,
            "sources": [source.model_dump() for source in sources],
        }
        text = json.dumps(everything, sort_keys=True)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def generate_answer(self, question: str, sources: List[MinimalSource]) -> str:
        """Run the model: build the prompt from the sources and generate"""
        context = self.build_context(sources)
        if not context:
            return ANSWER_WHEN_NO_SOURCE
        output = self.load_model()(
            self.build_chat_messages(question, context),
            max_new_tokens=self.max_answer_tokens,
            do_sample=False,  # always pick the most likely word
            repetition_penalty=1.1,  # small models tend to loop
            return_full_text=False,  # only the answer, not the prompt
            # Qwen3 can "think out loud" first; slow and not needed here.
            tokenizer_encode_kwargs={"enable_thinking": False},
        )
        answer = str(output[0]["generated_text"]).strip()
        return answer or "The model did not produce an answer."

    def answer_question(self, question: str, sources: List[MinimalSource]) -> str:
        """Answer from the cache if possible, otherwise generate (and remember)"""
        if not sources:
            return ANSWER_WHEN_NO_SOURCE
        key = self.cache_key(question, sources)
        if key in self.cache:
            self.cache_hits += 1
            return self.cache[key]
        answer = self.generate_answer(question, sources)
        self.cache[key] = answer
        self.save_cache()  # right away: a long run stopped halfway keeps its answers
        return answer

    def answer_all(self, search_results: List[MinimalSearchResults]) -> List[MinimalAnswer]:
        """Answer every question of a ``search_dataset`` output"""
        answers: List[MinimalAnswer] = []
        for result in tqdm(search_results, desc="Answering", unit="question"):
            answer = self.answer_question(result.question, result.retrieved_sources)
            answers.append(MinimalAnswer(**result.model_dump(), answer=answer))
        return answers

    def save_cache(self) -> None:
        """Write the cached answers to disk (a failure only loses the cache)"""
        if self.cache_path is None:
            return
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(self.cache, indent=2), encoding="utf-8")
        except OSError:
            pass
