"""Convenience wrapper: delegate to scripts/train_model.py.

This file exists so users can run `python train_model.py` from the
project root and it will invoke the enhanced multi-class training
script located in `scripts/train_model.py`.
"""

import runpy
import os

if __name__ == "__main__":
    # Execute the script version in the scripts/ folder
    script_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts", "train_model.py")
    runpy.run_path(script_path, run_name="__main__")
