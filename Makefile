.PHONY: setup lint typecheck test check freeze capture results demo

HEAVY ?= ../build-queue/heavy.py
MODELS = qwen2.5-0.5b qwen2.5-1.5b

setup:  ## install, with the MLX back end on Apple silicon
	uv sync --extra mlx

lint:
	uv run ruff check .
	uv run ruff format --check .

typecheck:
	uv run mypy

test:
	uv run pytest

check: lint typecheck test

freeze:  ## rebuild the questions; refuses if they differ from results/frozen.json
	uv run idkprobe freeze

capture:  ## answer every question with both models, in resumable chunks through the heavy queue
	@for model in $(MODELS); do \
	  while :; do \
	    python3 $(HEAVY) --name idk-probe --max-minutes 8 -- \
	      uv run --no-sync idkprobe capture --model $$model --minutes 6.5; \
	    code=$$?; [ $$code -eq 3 ] || break; \
	  done; \
	  [ $$code -eq 0 ] || exit $$code; \
	done

results:  ## refit probes and baselines on stored readings, then rebuild the tables
	uv run idkprobe analyse
	uv run idkprobe report

demo:  ## offline: replays the gate on stored answers from the frozen test split
	uv run idkprobe demo --model qwen2.5-0.5b
	uv run idkprobe demo --model qwen2.5-1.5b
