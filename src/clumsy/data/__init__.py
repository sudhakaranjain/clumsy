"""
Recording demonstrations into datasets.

The LeRobot writer lives in :mod:`clumsy.data.lerobot_writer` and is not imported here,
because it needs the optional ``vla`` extra.
"""

from clumsy.data.base import DatasetWriter
from clumsy.data.recording import record_episode

__all__ = ["DatasetWriter", "record_episode"]
