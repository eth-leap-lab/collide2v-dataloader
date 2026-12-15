"""Polars-native loader for the COLLIDE-2V dataset.

Select, mix and stream events from the COLLIDE-2V dataset. `scan` returns a
``polars.LazyFrame``; everything after it is plain Polars.

See Also
--------
scan : Select and mix events.
list_processes : Processes, available events and cross sections.
list_collections : Collections, their views and their variables.
utils.pad_to_rect : List column to fixed-size array.
"""

from importlib.metadata import version

from collide2v import utils
from collide2v.core import list_collections, list_processes, scan

__version__ = version("collide2v")
__all__ = ["list_collections", "list_processes", "scan", "utils"]
