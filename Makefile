.PHONY: install dev data predict predict-valid evaluate analyze test lint clean

install:
	pip install -r requirements.txt

dev:
	pip install -r requirements-dev.txt

data:
	bash scripts/download_data.sh

predict:
	python scripts/predict.py --split test --out outputs/submission.csv

predict-valid:
	python scripts/predict.py --split valid --out outputs/submission_valid.csv

evaluate: predict-valid
	python scripts/evaluate.py outputs/submission_valid.csv

analyze:
	python scripts/analyze_submission.py outputs/submission.csv --sequences data/stanford-rna-3d-folding/test_sequences.csv

test:
	python -m pytest -q

lint:
	ruff check src scripts tests

clean:
	rm -rf outputs .pytest_cache
