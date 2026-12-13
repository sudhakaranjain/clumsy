# Common commands for Clumsy. Run `make` or `make help` to list them.
# Variables can be overridden per call, e.g. `make snapshot SEED=3`.

CONFIG     ?= configs/pick_place.yaml
SEED       ?= 0
EPISODES   ?= 100
WORKERS    ?= 3
OUT        ?= data/pick_place
MUJOCO_GL  ?= egl
export MUJOCO_GL

# The interactive viewer needs GLFW (not EGL) and crashes under GLFW's Wayland backend.
VIEWER_ENV := env -u MUJOCO_GL PYGLFW_LIBRARY_VARIANT=x11

.DEFAULT_GOAL := help

# Builds the scene without ClumsyEnv's offscreen renderers, which would mix EGL and GLFW contexts.
define VIEWER_PY
import mujoco, mujoco.viewer, numpy as np
from clumsy.config import load_config
from clumsy.sim import PandaRobot, SceneBuilder
from clumsy.tasks import PickPlaceTask
cfg = load_config("$(CONFIG)")
scene = SceneBuilder(cfg.scene, cfg.sim).build()
data = mujoco.MjData(scene.model)
PandaRobot(scene.model, data).reset_home()
task = PickPlaceTask(scene, cfg.task)
print(task.reset(scene.model, data, np.random.default_rng($(SEED))))
mujoco.mj_forward(scene.model, data)
mujoco.viewer.launch(scene.model, data)
endef
export VIEWER_PY

define SNAPSHOT_PY
import numpy as np, imageio.v3 as iio
from pathlib import Path
from clumsy.config import load_config
from clumsy.envs import ClumsyEnv
env = ClumsyEnv(load_config("$(CONFIG)"))
obs, info = env.reset(seed=$(SEED))
env.close()
out = Path("outputs/snapshot_$(SEED).png")
out.parent.mkdir(parents=True, exist_ok=True)
iio.imwrite(out, np.concatenate(list(obs["images"].values()), axis=1))
print(f"{out}: {info['instruction']}")
endef
export SNAPSHOT_PY

define DEMO_PY
import numpy as np, imageio.v3 as iio
from pathlib import Path
from clumsy.config import load_config
from clumsy.envs import ClumsyEnv
from clumsy.experts import PickPlaceExpert
cfg = load_config("$(CONFIG)")
env = ClumsyEnv(cfg)
expert = PickPlaceExpert(env, cfg.expert)
obs, info = env.reset(seed=$(SEED))
expert.reset()
frames = [np.concatenate(list(obs["images"].values()), axis=1)]
for step in range(1, env.max_episode_steps + 1):
    obs, _, terminated, truncated, step_info = env.step(expert.act())
    frames.append(np.concatenate(list(obs["images"].values()), axis=1))
    if terminated or truncated:
        break
env.close()
out = Path("outputs/demo_$(SEED).mp4")
out.parent.mkdir(parents=True, exist_ok=True)
iio.imwrite(out, np.stack(frames), fps=cfg.sim.control_hz)
print(f"{out}: {info['instruction']} | success={step_info['is_success']} after {step} steps")
endef
export DEMO_PY

.PHONY: help setup setup-vla stubs test test-fast cov lint check \
        viewer viewer-panda snapshot demo generate clean clean-all

##@ Help
help: ## Show this list of commands
	@awk 'BEGIN {FS = ":.*## "} \
		/^##@/ {printf "\n\033[1m%s\033[0m\n", substr($$0, 5)} \
		/^[a-zA-Z_-]+:.*## / {printf "  \033[36m%-13s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)
	@printf "\nVariables: CONFIG=%s SEED=%s EPISODES=%s WORKERS=%s OUT=%s\n" \
		"$(CONFIG)" "$(SEED)" "$(EPISODES)" "$(WORKERS)" "$(OUT)"

##@ Setup
setup: ## Create the venv with core + dev deps, git hooks (commit, push, checkout) and stubs
	uv sync
	uv run pre-commit install --hook-type pre-commit --hook-type pre-push --hook-type post-checkout
	$(MAKE) stubs

# MuJoCo's functions live in compiled modules without type stubs, so editors (Pylance) can't see
# them. Generated per installed MuJoCo version; rerun after upgrading it.
stubs: ## Generate MuJoCo type stubs into typings/ for editor autocompletion
	rm -rf typings/mujoco
	uv run --with pybind11-stubgen==2.5.5 pybind11-stubgen mujoco -o typings --ignore-all-errors

setup-vla: ## Add LeRobot / torch for dataset writing and VLA training
	uv sync --extra vla

##@ Quality
test: ## Run the full test suite
	uv run pytest

test-fast: ## Run tests, skipping ones marked slow
	uv run pytest -m "not slow"

cov: ## Run tests with a coverage report
	uv run pytest --cov=clumsy --cov-report=term-missing

lint: ## Run file checks, uv-lock, ruff, ruff-format, pydoclint and mypy (pre-commit)
	uv run pre-commit run --all-files

check: lint test ## Lint + full tests; run before committing

##@ Simulation
viewer: ## Open the workcell in the interactive viewer (CONFIG, SEED)
	$(VIEWER_ENV) uv run python -c "$$VIEWER_PY"

viewer-panda: ## Open the bare Menagerie Panda in the interactive viewer
	$(VIEWER_ENV) uv run python -m mujoco.viewer --mjcf "$$(uv run python -c \
		'from pathlib import Path; from robot_descriptions import panda_mj_description as d; \
		print(Path(d.MJCF_PATH).with_name("scene.xml"))')"

snapshot: ## Save front + wrist images of a reset to outputs/snapshot_SEED.png
	uv run python -c "$$SNAPSHOT_PY"

demo: ## Run the scripted expert for one episode; video to outputs/demo_SEED.mp4
	uv run python -c "$$DEMO_PY"

##@ Data
generate: ## Record EPISODES expert demos into a new LeRobot dataset at OUT (WORKERS processes)
	uv run python -m clumsy.data.generate --out $(OUT) --episodes $(EPISODES) \
		--workers $(WORKERS) --config $(CONFIG)

##@ Housekeeping
clean: ## Remove caches and coverage output
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov
	find . -type d -name __pycache__ -not -path "./.venv/*" -exec rm -rf {} +

clean-all: clean ## Also remove the venv and stubs (keeps data/ and outputs/)
	rm -rf .venv typings
