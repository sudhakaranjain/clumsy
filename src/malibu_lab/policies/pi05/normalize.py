"""
Quantile normalisation of robot state and actions to ``[-1, 1]``, as pi0.5 expects.

Each dimension's 1st percentile maps to -1 and its 99th to +1; values beyond are clipped. Using
percentiles instead of min/max keeps a few outlier frames from squashing everything else.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

LOW_QUANTILE = 0.01
HIGH_QUANTILE = 0.99
_EPS = 1e-6


@dataclass(frozen=True)
class QuantileNormalizer:
    """
    Per-dimension affine map from ``[low, high]`` to ``[-1, 1]`` for state and actions.

    :ivar state_low: 1st percentile of each state dimension.
    :ivar state_high: 99th percentile of each state dimension.
    :ivar action_low: 1st percentile of each action dimension.
    :ivar action_high: 99th percentile of each action dimension.
    """

    state_low: tuple[float, ...]
    state_high: tuple[float, ...]
    action_low: tuple[float, ...]
    action_high: tuple[float, ...]

    @classmethod
    def fit(cls, states: NDArray[np.floating], actions: NDArray[np.floating]) -> QuantileNormalizer:
        """
        Compute the percentiles from every frame of a dataset.

        :param states: All states, shape ``(N, state_dim)``.
        :param actions: All actions, shape ``(N, action_dim)``.

        :returns: The fitted normaliser.
        """
        s_low, s_high = np.quantile(states, [LOW_QUANTILE, HIGH_QUANTILE], axis=0)
        a_low, a_high = np.quantile(actions, [LOW_QUANTILE, HIGH_QUANTILE], axis=0)
        return cls(
            state_low=tuple(float(v) for v in s_low),
            state_high=tuple(float(v) for v in s_high),
            action_low=tuple(float(v) for v in a_low),
            action_high=tuple(float(v) for v in a_high),
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> QuantileNormalizer:
        """
        Rebuild a normaliser saved with :meth:`to_dict`.

        :param data: Dictionary with the four percentile lists.

        :returns: The normaliser.
        """
        return cls(**{key: tuple(float(v) for v in values) for key, values in data.items()})

    def to_dict(self) -> dict[str, list[float]]:
        """
        Serialise to JSON-friendly lists.

        :returns: The four percentile lists by field name.
        """
        return {
            "state_low": list(self.state_low),
            "state_high": list(self.state_high),
            "action_low": list(self.action_low),
            "action_high": list(self.action_high),
        }

    def normalize_state(self, state: Tensor) -> Tensor:
        """
        Map raw states to ``[-1, 1]``.

        :param state: Raw states, last dimension ``state_dim``.

        :returns: Normalised, clipped states.
        """
        return _to_unit(state, self.state_low, self.state_high)

    def normalize_action(self, action: Tensor) -> Tensor:
        """
        Map raw actions to ``[-1, 1]``.

        :param action: Raw actions, last dimension ``action_dim``.

        :returns: Normalised, clipped actions.
        """
        return _to_unit(action, self.action_low, self.action_high)

    def unnormalize_action(self, action: Tensor) -> Tensor:
        """
        Map normalised actions back to robot units.

        :param action: Actions in ``[-1, 1]``, last dimension ``action_dim``.

        :returns: Raw actions.
        """
        low, high = _bounds(action, self.action_low, self.action_high)
        return (action + 1) / 2 * (high - low + _EPS) + low


def _bounds(x: Tensor, low: tuple[float, ...], high: tuple[float, ...]) -> tuple[Tensor, Tensor]:
    kwargs: dict[str, Any] = {"dtype": x.dtype, "device": x.device}
    return torch.tensor(low, **kwargs), torch.tensor(high, **kwargs)


def _to_unit(x: Tensor, low: tuple[float, ...], high: tuple[float, ...]) -> Tensor:
    lo, hi = _bounds(x, low, high)
    return ((x - lo) / (hi - lo + _EPS) * 2 - 1).clamp(-1.0, 1.0)
