"""Run numerical checks and paper measurements. Optionally compile shader examples."""
import argparse
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
CHECKS = [
    ["area/example.py"],
    ["ibl/demo.py"],
    ["checks/packed_atlas.py"],
    ["solar/prepare.py", "check"],
    ["restir/check.py"],
    ["../experiments/pixel.py"],
    ["../experiments/run.py"],
]
SHADERS = [
    "area/example.hlsl", "checks/lookup.hlsl", "restir/check_reuse.hlsl",
    "ibl/mixed.hlsl",
]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dxc", help="optional path to the DirectX Shader Compiler")
    args = parser.parse_args()
    for command in CHECKS:
        subprocess.run([sys.executable, "-B", *command], cwd=ROOT, check=True)
    if args.dxc:
        for shader in SHADERS:
            subprocess.run([args.dxc, "-T", "cs_6_0", "-E", "main", "-WX",
                            "-Ges", shader, "-Fo", os.devnull], cwd=ROOT, check=True)
            print(f"Compiled {shader}", flush=True)
