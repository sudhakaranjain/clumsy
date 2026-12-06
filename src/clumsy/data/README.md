# `clumsy.data`: recording demonstrations

Back to the [package code map](../README.md).

Expert episodes are stored as a [LeRobot](https://github.com/huggingface/lerobot) dataset (format
v3.0), which VLA trainers load directly. Writing needs the `vla` extra (`make setup-vla`), which
brings LeRobot and a CPU-only PyTorch: LeRobot's dataset code imports torch even just to write.

```python
from clumsy.data import record_episode
from clumsy.data.lerobot_writer import LeRobotDatasetWriter
from clumsy.experts import PickPlaceExpert

expert = PickPlaceExpert(env, env.config.expert)
with LeRobotDatasetWriter(env, "data/pick_place", env.config.dataset) as writer:
    for seed in range(10):
        record_episode(env, expert, writer, seed)  # True if saved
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
| `repo_id` | `clumsy/pick_place` | dataset name (local only; nothing is pushed to the hub) |
| `use_videos` | `true` | store cameras as video (compact) instead of PNG images |
| `vcodec` | `libsvtav1` | video codec; `h264` is the fallback if AV1 is unavailable |

## Reading a dataset back

```python
from lerobot.datasets.lerobot_dataset import LeRobotDataset

ds = LeRobotDataset("clumsy/pick_place", root="data/pick_place", video_backend="pyav")
item = ds[0]  # dict of tensors; images are (3, H, W) floats in [0, 1]; item["task"] is the text
```

`video_backend="pyav"` uses the FFmpeg bundled with PyAV. LeRobot's default decoder, `torchcodec`,
needs FFmpeg installed system-wide (`sudo apt install ffmpeg`), which this machine doesn't have.
