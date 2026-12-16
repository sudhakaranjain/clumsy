"""
Generate a LeRobot dataset of expert demonstrations with parallel workers.

Usage: ``python -m malibu_lab.robots.clumsy.data.generate --episodes 500 --out data/pick_place
--workers 3`` (or ``make generate``). Each worker records its share of episodes into a partial
dataset under ``<out>.parts/``; the parts are then merged into ``<out>`` and deleted. Requires the
``vla`` extra.
"""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")
# SVT-AV1 (the video encoder) prints a banner for every episode; 1 keeps errors only.
os.environ.setdefault("SVT_LOG", "1")

import multiprocessing  # noqa: E402
import shutil  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402

import tyro  # noqa: E402
from lerobot.datasets.aggregate import aggregate_datasets  # noqa: E402
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata  # noqa: E402

from malibu_lab.robots.clumsy.config import DEFAULT_CONFIG, load_config  # noqa: E402
from malibu_lab.robots.clumsy.data.lerobot_writer import LeRobotDatasetWriter  # noqa: E402
from malibu_lab.robots.clumsy.data.recording import record_episode  # noqa: E402
from malibu_lab.robots.clumsy.envs import ClumsyEnv  # noqa: E402
from malibu_lab.robots.clumsy.experts import PickPlaceExpert  # noqa: E402
from malibu_lab.robots.clumsy.randomization import ActionNoise  # noqa: E402

PROGRESS_EVERY = 10
MAX_ATTEMPTS_PER_EPISODE = 3


@dataclass(frozen=True)
class GenerateArgs:
    """
    Record expert demonstrations into a new LeRobot dataset.

    :ivar out: Directory of the new dataset; must not exist yet.
    :ivar episodes: Number of successful episodes to record.
    :ivar workers: Number of parallel worker processes.
    :ivar config: YAML configuration file.
    :ivar seed_start: First episode seed; seeds are consecutive from here.
    """

    out: Path
    episodes: int = 100
    workers: int = 3
    config: Path = DEFAULT_CONFIG
    seed_start: int = 0


@dataclass(frozen=True)
class WorkerJob:
    """
    One worker's share of the generation.

    :ivar index: Worker number, ``0 .. workers - 1``.
    :ivar episodes: Successful episodes this worker must record.
    :ivar seeds: First seed and stride; the worker uses ``first, first + stride, ...``.
    :ivar root: Directory of this worker's partial dataset.
    :ivar config: YAML configuration file.
    """

    index: int
    episodes: int
    seeds: tuple[int, int]
    root: Path
    config: Path


@dataclass(frozen=True)
class WorkerResult:
    """
    What a worker recorded.

    :ivar root: Directory of its partial dataset.
    :ivar saved: Episodes saved.
    :ivar attempted: Episodes run, including failed ones that were discarded.
    """

    root: Path
    saved: int
    attempted: int


def split_episodes(total: int, workers: int) -> list[int]:
    """
    Divide episodes as evenly as possible across workers.

    :param total: Number of episodes.
    :param workers: Number of workers.

    :returns: Episodes per worker; workers that would get none are left out.
    """
    base, extra = divmod(total, workers)
    shares = [base + (1 if k < extra else 0) for k in range(workers)]
    return [share for share in shares if share > 0]


def record_part(job: WorkerJob) -> WorkerResult:
    """
    Record one worker's episodes into its own partial dataset.

    Failed episodes are discarded and the next seed is tried until the quota is met.

    :param job: The worker's share.

    :returns: Where the part was written and how many episodes were saved and tried.

    :raises RuntimeError: If too many episodes fail (more than
        ``MAX_ATTEMPTS_PER_EPISODE`` attempts per requested episode).
    """
    cfg = load_config(job.config)
    env = ClumsyEnv(cfg)
    expert = PickPlaceExpert(env, cfg.expert)
    noise = ActionNoise(cfg.noise, env.robot.arm_joint_limits)
    first, stride = job.seeds
    saved = attempted = 0
    try:
        with LeRobotDatasetWriter(env, job.root, cfg.dataset, parallel_encoding=False) as writer:
            while saved < job.episodes:
                if attempted >= MAX_ATTEMPTS_PER_EPISODE * job.episodes:
                    raise RuntimeError(
                        f"worker {job.index}: only {saved} of {attempted} episodes succeeded"
                    )
                seed = first + attempted * stride
                success = record_episode(env, expert, writer, seed, noise)
                attempted += 1
                if not success:
                    continue
                saved += 1
                if saved % PROGRESS_EVERY == 0 or saved == job.episodes:
                    print(f"[worker {job.index}] {saved}/{job.episodes} saved", flush=True)
    finally:
        env.close()
    return WorkerResult(job.root, saved, attempted)


def generate(args: GenerateArgs) -> LeRobotDatasetMetadata:
    """
    Record ``args.episodes`` successful episodes in parallel and merge them into one dataset.

    :param args: Output directory, episode count, workers, config and first seed.

    :returns: Metadata of the merged dataset.

    :raises FileExistsError: If the output directory or its parts directory already exists.
    """
    out = args.out
    parts_dir = out.with_name(out.name + ".parts")
    for path in (out, parts_dir):
        if path.exists():
            raise FileExistsError(f"{path} already exists; choose a new --out")

    shares = split_episodes(args.episodes, args.workers)
    stride = len(shares)
    jobs = [
        WorkerJob(k, share, (args.seed_start + k, stride), parts_dir / f"part_{k}", args.config)
        for k, share in enumerate(shares)
    ]
    parts_dir.mkdir(parents=True)
    repo_id = load_config(args.config).dataset.repo_id
    try:
        # spawn, not fork: forking a process that already runs MuJoCo/EGL or torch threads can
        # hang. Not multiprocessing.Pool: its daemonic workers may not start the processes
        # LeRobot uses to encode videos.
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(len(jobs), mp_context=context) as pool:
            results = list(pool.map(record_part, jobs))
        aggregate_datasets(
            repo_ids=[repo_id] * len(results),
            aggr_repo_id=repo_id,
            roots=[result.root for result in results],
            aggr_root=out,
        )
    finally:
        shutil.rmtree(parts_dir, ignore_errors=True)

    saved = sum(result.saved for result in results)
    attempted = sum(result.attempted for result in results)
    print(f"{saved} episodes saved out of {attempted} attempted ({saved / attempted:.0%} success)")
    return LeRobotDatasetMetadata(repo_id, root=out)


def main() -> None:
    """Command-line entry point."""
    start = time.perf_counter()
    meta = generate(tyro.cli(GenerateArgs))
    size_mb = sum(f.stat().st_size for f in meta.root.rglob("*") if f.is_file()) / 1e6
    minutes = (time.perf_counter() - start) / 60
    print(
        f"{meta.root}: {meta.total_episodes} episodes, {meta.total_frames} frames, "
        f"{size_mb:.1f} MB, {minutes:.1f} min"
    )


if __name__ == "__main__":
    main()
