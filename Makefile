.PHONY: setup check s3-up s3-down ingest data infra-up experiments infra-down \
	export serve-up verify load-test serve-down

SERVING_CONFIG ?= configs/serving.yaml
VERIFY_ARGS ?=
LOAD_TEST_ARGS ?=
export SERVING_CONFIG

setup:
	uv sync --locked --all-groups
	uv run --locked pre-commit install

check:
	uv run --locked ruff check .
	uv run --locked ruff format --check .
	uv run --locked mypy

s3-up:
	docker compose up -d rustfs s3-init

s3-down:
	docker compose down

ingest:
	uv run --locked python -m ai_project.ingest

data:
	uv run --locked python -m ai_project.pipeline

infra-up:
	docker compose build training
	docker compose up -d rustfs s3-init postgres mlflow

experiments:
	@set -e; for index in 0 1 2 3 4 5 6; do \
		echo "Starting experiment container $$index"; \
		docker compose --profile training run --rm \
			-e CONFIG=$(or $(CONFIG),configs/grid.yaml) \
			-e GRID_INDEX=$$index training; \
	done

infra-down:
	docker compose down

export:
	uv run --locked python -m ai_project.export_model "$(SERVING_CONFIG)"

serve-up:
	docker compose build api
	docker compose up -d --wait --wait-timeout 180 api

verify:
	uv run --locked python -m ai_project.verify_service "$(SERVING_CONFIG)" $(VERIFY_ARGS)

load-test:
	uv run --locked python -m ai_project.load_test "$(SERVING_CONFIG)" $(LOAD_TEST_ARGS)

serve-down:
	docker compose --profile serving --profile training stop
