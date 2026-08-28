.PHONY: install data retrieval incremental streaming deep-ranking full pipeline test serve clean

install:
	uv sync --extra all

data:
	uv run recsys-lab generate --config configs/local.yaml

retrieval:
	uv run recsys-lab train-retrieval --config configs/local.yaml

incremental: retrieval
	uv run recsys-lab train-incremental-retrieval --config configs/local.yaml

streaming: data
	uv run recsys-lab replay-stream --config configs/local.yaml

deep-ranking:
	uv run recsys-lab train-deep-ranker --config configs/local.yaml

full:
	uv run recsys-lab run-all --config configs/local.yaml

pipeline:
	uv run recsys-lab pipeline --config configs/local.yaml

test:
	uv run pytest -q

serve:
	uv run uvicorn recsys_lab.serving.app:app --reload --port 8080

clean:
	rm -rf artifacts data/generated .pytest_cache .ruff_cache
