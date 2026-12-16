from pathlib import Path

import pytest

pytest.importorskip("lerobot", reason="needs the vla extra: make setup-vla")

from clumsy.data.generate import GenerateArgs, generate, split_episodes  # noqa: E402

CONFIG = Path(__file__).resolve().parents[2] / "configs" / "pick_place.yaml"


@pytest.mark.parametrize(
    ("total", "workers", "expected"),
    [(10, 3, [4, 3, 3]), (6, 6, [1] * 6), (2, 6, [1, 1]), (0, 4, [])],
)
def test_split_episodes(total: int, workers: int, expected: list[int]) -> None:
    assert split_episodes(total, workers) == expected


def test_refuses_existing_output(tmp_path: Path) -> None:
    with pytest.raises(FileExistsError):
        generate(GenerateArgs(out=tmp_path, episodes=1, workers=1, config=CONFIG))


@pytest.mark.slow
def test_workers_merge_into_one_dataset(tmp_path: Path) -> None:
    out = tmp_path / "pick_place"
    meta = generate(GenerateArgs(out=out, episodes=4, workers=2, config=CONFIG))
    assert meta.total_episodes == 4
    assert meta.total_frames > 4 * 100
    assert not (tmp_path / "pick_place.parts").exists()
