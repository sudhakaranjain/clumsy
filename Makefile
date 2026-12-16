# Common commands for malibu-lab. Run `make` or `make help` to list them.
# Variables can be overridden per call, e.g. `make snapshot SEED=3`.

# Optional extras to install. `uv sync` removes any extra not listed, so this is the full set:
# e.g. `make setup EXTRAS="vla cu128"` on a GPU training machine (no simulator).
EXTRAS     ?= clumsy vla cpu
CONFIG     ?= src/malibu_lab/robots/clumsy/configs/pick_place.yaml
SEED       ?= 0
EPISODES   ?= 100
WORKERS    ?= 3
OUT        ?= data/pick_place
MUJOCO_GL  ?= egl
export MUJOCO_GL

.DEFAULT_GOAL := help

.PHONY: help setup sync stubs test test-fast cov lint check \
        viewer viewer-panda snapshot demo readme-video generate train-smoke tensorboard \
        clean clean-all

##@ Help
help: ## Show this list of commands
	@awk 'BEGIN {FS = ":.*## "} \
		/^##@/ {printf "\n\033[1m%s\033[0m\n", substr($$0, 5)} \
		/^[a-zA-Z_-]+:.*## / {printf "  \033[36m%-13s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)
	@printf "\nVariables: EXTRAS=\"%s\" CONFIG=%s SEED=%s EPISODES=%s WORKERS=%s OUT=%s\n" \
		"$(EXTRAS)" "$(CONFIG)" "$(SEED)" "$(EPISODES)" "$(WORKERS)" "$(OUT)"

##@ Setup
setup: sync ## Install core + dev deps and EXTRAS, git hooks (commit, push, checkout), stubs
	uv run pre-commit install --hook-type pre-commit --hook-type pre-push --hook-type post-checkout
	$(if $(filter clumsy,$(EXTRAS)),$(MAKE) stubs)

sync: ## Install core + dev deps and exactly the EXTRAS (removes extras not listed)
	uv sync $(foreach e,$(EXTRAS),--extra $(e))

# MuJoCo's functions live in compiled modules without type stubs, so editors (Pylance) can't see
# them. Generated per installed MuJoCo version; rerun after upgrading it.
stubs: ## Generate MuJoCo type stubs into typings/ (needs the clumsy extra)
	rm -rf typings/mujoco
	uv run --with pybind11-stubgen==2.5.5 pybind11-stubgen mujoco -o typings --ignore-all-errors

##@ Quality
test: ## Run the full test suite
	uv run pytest

test-fast: ## Run tests, skipping ones marked slow
	uv run pytest -m "not slow"

cov: ## Run tests with a coverage report
	uv run pytest --cov=malibu_lab --cov-report=term-missing

lint: ## Run file checks, uv-lock, ruff, ruff-format, pydoclint and mypy (pre-commit)
	uv run pre-commit run --all-files

check: lint test ## Lint + full tests; run before committing

##@ Simulation
viewer: ## Open the workcell in the interactive viewer (CONFIG, SEED)
	uv run python scripts/viewer.py --seed $(SEED) --config $(CONFIG)

viewer-panda: ## Open the bare Menagerie Panda in the interactive viewer
	uv run python scripts/viewer_panda.py

snapshot: ## Save front + wrist images of a reset to outputs/snapshot_SEED.png
	uv run python scripts/snapshot.py --seed $(SEED) --config $(CONFIG)

demo: ## Run the scripted expert for one episode; video to outputs/demo_SEED.mp4
	uv run python scripts/demo.py --seed $(SEED) --config $(CONFIG)

readme-video: ## Render the README demo clip (2x2 episodes) to .media/readme/pick_place_demo.webp
	uv run python scripts/readme_video.py --config $(CONFIG)

##@ Data
generate: ## Record EPISODES expert demos into a new LeRobot dataset at OUT (WORKERS processes)
	uv run python -m malibu_lab.robots.clumsy.data.generate --out $(OUT) --episodes $(EPISODES) \
		--workers $(WORKERS) --config $(CONFIG)

##@ Training
train-smoke: ## Train a tiny random pi0.5 for 20 CPU steps on OUT (outputs/train/smoke)
	rm -rf outputs/train/smoke
	uv run python scripts/train_pi05.py --data $(OUT) --out outputs/train/smoke --tiny \
		--steps 20 --num-workers 2 --device cpu

tensorboard: ## Serve TensorBoard for the runs in outputs/train
	uv run tensorboard --logdir outputs/train

##@ Housekeeping
clean: ## Remove caches and coverage output
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov
	find . -type d -name __pycache__ -not -path "./.venv/*" -exec rm -rf {} +

clean-all: clean ## Also remove the venv and stubs (keeps data/ and outputs/)
	rm -rf .venv typings
