#!/usr/bin/env python3
"""Gradio app for SMPC demo."""

import sys
import os
from pathlib import Path

# Add src to path
project_root = Path(__file__).parent.parent
src_path = project_root / "src"
sys.path.insert(0, str(src_path))

from smpc.viz.dashboards import DashboardGenerator

def main():
    """Run Gradio app."""
    dashboard = DashboardGenerator()
    interface = dashboard.create_gradio_interface()
    interface.launch(server_name="0.0.0.0", server_port=7860, share=False)

if __name__ == "__main__":
    main()
