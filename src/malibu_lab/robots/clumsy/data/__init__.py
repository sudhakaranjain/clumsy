"""
Recording demonstrations into datasets.

The LeRobot writer lives in :mod:`malibu_lab.robots.clumsy.data.lerobot_writer` and is not
imported here, because it needs the optional ``vla`` extra.
"""

from malibu_lab.robots.clumsy.data.base import DatasetWriter
from malibu_lab.robots.clumsy.data.recording import record_episode

__all__ = ["DatasetWriter", "record_episode"]
