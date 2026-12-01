"""Collect the active pilot tests when the separate study dependencies are installed."""
from importlib.util import find_spec

collect_ignore = ["historical_tools", "work"]
if find_spec("cv2") is None:
    collect_ignore.append("outputs/research/test_pipeline.py")
