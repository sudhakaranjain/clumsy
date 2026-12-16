"""Variety for the recorded data: visual domain randomisation and recording-time action noise."""

from malibu_lab.robots.clumsy.randomization.noise import ActionNoise
from malibu_lab.robots.clumsy.randomization.visual import VisualRandomizer

__all__ = ["ActionNoise", "VisualRandomizer"]
