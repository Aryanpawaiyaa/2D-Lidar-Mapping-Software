"""Pytest configuration and environment bootstrap."""

import os
import sys

# Ensure project root is in sys.path
_proj_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _proj_dir not in sys.path:
    sys.path.insert(0, _proj_dir)

# Remove incompatible ROS system packages that conflict with Python 3.15
sys.path = [p for p in sys.path if "opt/ros" not in p and "python3.14" not in p]
