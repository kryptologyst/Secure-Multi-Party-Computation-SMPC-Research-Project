#!/usr/bin/env python3
"""Streamlit app for SMPC demo."""

import sys
import os
from pathlib import Path

# Add src to path
project_root = Path(__file__).parent.parent
src_path = project_root / "src"
sys.path.insert(0, str(src_path))

from smpc.viz.dashboards import DashboardGenerator

def main():
    """Run Streamlit app."""
    dashboard = DashboardGenerator()
    dashboard.create_streamlit_dashboard()

if __name__ == "__main__":
    main()
