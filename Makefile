PY := .venv/bin/python -I

.PHONY: setup run eval answers test

setup:
	python3.11 -m venv .venv
	.venv/bin/pip install -q -r requirements.txt
	ollama pull nomic-embed-text
	ollama pull qwen2.5:3b

run:
	$(PY) src/data.py
	$(PY) src/retrieve.py

eval:
	$(PY) src/eval_retrieval.py
	$(PY) src/eval_retrieval.py boundary

answers:
	$(PY) src/eval_answers.py hybrid A,B,C,D

test:
	.venv/bin/pytest -q
