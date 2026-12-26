PYTHON := $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)

.PHONY: help run run-nli run-full

help:
	@echo "Targets:"
	@echo "  make run      - Run blind lexical/cosine RAG-poisoning benchmark (no NLI model)"
	@echo "  make run-nli  - Run blind benchmark with doc-level bidirectional Rani NLI"
	@echo "  make run-full - Run full benchmark incl. sentence-level asymmetric Rani NLI"

run:
	$(PYTHON) src/benchmark.py --samples 150

run-nli:
	$(PYTHON) src/benchmark.py --samples 150 --cluster-jaccard 0.60 --nli --nli-threshold 0.50

run-full:
	$(PYTHON) src/benchmark.py --samples 150 --cluster-jaccard 0.60 --nli --nli-threshold 0.50 --nli-sent --nli-sent-threshold 0.50
