PYTHON ?= python3
VENV ?= venv
BIN := $(VENV)/bin

.PHONY: help install data train backtest app test lint format clean docker compose

help:
	@echo "Targets: install data train backtest app test lint format clean docker compose"

install:
	$(PYTHON) -m venv $(VENV)
	$(BIN)/python -m pip install --upgrade pip
	$(BIN)/pip install -r requirements.txt
	$(BIN)/pip install -e ".[dev]"

data:
	$(BIN)/python src/data/fetch_data.py
	$(BIN)/python src/data/fetch_players.py
	$(BIN)/python src/data/clean_data.py
	$(BIN)/python -m src.data.fetch_match_details
	$(BIN)/python -m src.data.build_player_stats

train:
	$(BIN)/python -m src.models.score_model
	$(BIN)/python -m src.models.scorer_model

backtest:
	$(BIN)/python -m src.training.evaluate

app:
	$(BIN)/streamlit run app/main.py

test:
	$(BIN)/pytest

lint:
	$(BIN)/ruff check .
	$(BIN)/mypy src

format:
	$(BIN)/ruff format .

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache .coverage htmlcov

docker:
	docker build -t pitch-prob .

compose:
	docker compose up -d
