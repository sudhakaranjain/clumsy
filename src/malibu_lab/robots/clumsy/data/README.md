# `malibu_lab.robots.clumsy.data`: recording demonstrations

Back to the [package code map](../README.md).

Expert episodes are stored as a [LeRobot](https://github.com/huggingface/lerobot) dataset (format
v3.0), which VLA trainers load directly. Writing needs the `vla` and `cpu` extras (both in `make setup`'s
default), which bring LeRobot and a CPU-only PyTorch: LeRobot's dataset code imports torch even just
to write.

## Generating a dataset: `make generate`

```bash
make generate EPISODES=500 WORKERS=3 OUT=data/pick_place
# = uv run python -m malibu_lab.robots.clumsy.data.generate --out data/pick_place --episodes 500 --workers 3
```

- Records exactly `EPISODES` **successful** episodes with visual randomisation and action noise
  (see [randomization/README.md](../randomization/README.md) for what varies and why).
- Seeds start at `--seed-start` (default 0) and run consecutively.
- `OUT` must not exist yet. It never appends to an old dataset.
- Runs `WORKERS` processes in parallel, each writing a partial dataset under `OUT.parts/`. When
  they finish, the parts are merged with LeRobot's `aggregate_datasets()` and deleted. If a
  worker fails, the parts are deleted too.
- A failed episode (for example a grasp spoiled by noise) is discarded, and the worker tries its
  next seed. The summary reports episodes saved / attempted.
- Two FFmpeg "moov atom" lines per episode are LeRobot's encoder talking; they're harmless.

**Speed on this laptop** (i5-1135G7: 4 cores, Intel Iris Xe): about 10 s per episode on one
worker. Most of each step (27 of 32 ms) is rendering the two cameras on the single integrated
GPU, which all workers share. So extra workers mostly wait for the GPU: 3 workers are about 1.8×
faster than one (24 episodes in 2.2 min), and 6 workers are no faster than 3. Hence the default
`WORKERS=3`, roughly 3.5 min per 100 episodes. A machine with a discrete GPU or more cores scales
further. A given seed always produces the same episode. With the same `EPISODES`, `WORKERS` and
`--seed-start`, the whole dataset is reproducible. Changing `WORKERS` changes which seeds are
retried after failures, and the episode order.

## Recording from Python

```python
from malibu_lab.robots.clumsy.data import record_episode
from malibu_lab.robots.clumsy.data.lerobot_writer import LeRobotDatasetWriter
from malibu_lab.robots.clumsy.experts import PickPlaceExpert

expert = PickPlaceExpert(env, env.config.expert)
with LeRobotDatasetWriter(env, "data/pick_place", env.config.dataset) as writer:
    for seed in range(10):
        record_episode(env, expert, writer, seed)  # True if saved; add noise=ActionNoise(...)
```

The `with` block matters: the dataset is only loadable after `finalize()`, which leaving the block
calls (also after an error; unsaved frames are dropped).

## What one frame holds

| Key | Shape / type | Meaning |
| --- | --- | --- |
| `observation.images.front`, `observation.images.wrist` | `(256, 256, 3)` video | camera views (one per configured camera) |
| `observation.state` | `(8,)` float32 | `joint1…joint7` (rad), `gripper_width` (m) |
| `action` | `(8,)` float32 | `joint1…joint7` targets (rad), `gripper` opening in [0, 1] |
| `task` | string | the instruction, e.g. "put the red cube in the box" |

LeRobot adds `timestamp`, `frame_index`, `episode_index`, `index` and `task_index`. Frames are at the
control rate (20 fps).

- **Pairing:** each frame holds the observation *before* a step and the action the expert chose
  from it, the (input, label) pair for behaviour cloning. The final observation has no action and
  is not stored.
- **Success only:** `record_episode` saves an episode only if the cube ends in the box; failures
  are discarded.
- **Size:** about 0.7 MB per episode (~155 frames), almost all of it AV1 video.

## Settings (`DatasetConfig`, `dataset:` in the YAML)

| Field | Default | Meaning |
| --- | --- | --- |
| `repo_id` | `malibu-lab/clumsy_pick_place` | dataset name (local only; nothing is pushed to the hub) |
| `use_videos` | `true` | store cameras as video (compact) instead of PNG images |
| `vcodec` | `libsvtav1` | video codec; `h264` is the fallback if AV1 is unavailable |

## Reading a dataset back

```python
from lerobot.datasets.lerobot_dataset import LeRobotDataset

ds = LeRobotDataset("malibu-lab/clumsy_pick_place", root="data/pick_place")
item = ds[0]  # dict of tensors; images are (3, H, W) floats in [0, 1]; item["task"] is the text
```

LeRobot decodes the videos with `torchcodec`, which needs FFmpeg installed system-wide
(`sudo apt install ffmpeg`). Without it, pass `video_backend="pyav"`: slower, but it uses the
FFmpeg bundled with PyAV.

If `root` doesn't exist, `LeRobotDataset` tries to download `repo_id` from the Hugging Face hub
and fails with a 401 "Repository Not Found". That error means the path is wrong.
