import pytest

pytest.importorskip("torch", reason="needs the vla extra (make setup)")

from malibu_lab.training import DEFAULT_TRAIN_CONFIG, TrainConfig, load_train_config  # noqa: E402


def test_default_yaml_matches_dataclass_defaults() -> None:
    assert load_train_config(DEFAULT_TRAIN_CONFIG) == TrainConfig()


@pytest.mark.parametrize("change", [{"backbone_dtype": "float16"}, {"steps": 0}])
def test_train_config_validation(change: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        TrainConfig(**change)  # type: ignore[arg-type]
