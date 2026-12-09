"""Offline local dashboard that visualises the runtime JSONL log (stdlib only, optional)."""

from .server import DashboardState, LogTailer, make_server

__all__ = ["DashboardState", "LogTailer", "make_server"]
