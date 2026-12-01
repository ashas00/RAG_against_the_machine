PYTHON  = uv run python
MODULE  = src
ARGS   ?= --help

.PHONY: install run debug clean lint lint-strict index serve

install:
	uv sync

run:
	$(PYTHON) -m $(MODULE) $(ARGS)

debug:
	$(PYTHON) -m pdb -m $(MODULE) $(ARGS)

clean:
	find . -type d -name "__pycache__" -prune -exec rm -rf {} +
	rm -rf .mypy_cache .pytest_cache

lint:
	uv run flake8 .
	uv run mypy . --warn-return-any --warn-unused-ignores \
		--ignore-missing-imports --disallow-untyped-defs \
		--check-untyped-defs

lint-strict:
	uv run flake8 .
	uv run mypy . --strict --ignore-missing-imports

# Convenience targets (not required by the subject)
index:
	$(PYTHON) -m $(MODULE) index --max_chunk_size 2000

# Bonus: local HTTP API on http://127.0.0.1:8000 (documentation on /docs)
serve:
	$(PYTHON) -m $(MODULE) serve
