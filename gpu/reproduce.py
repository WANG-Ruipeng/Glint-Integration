"""Rebuild the paper's D3D12 experiments from source and public assets."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

from assets import prepare

GPU = Path(__file__).resolve().parent
ROOT = GPU.parent
CASES = ("area", "ibl", "panels", "solar")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("assets", "smoke", *CASES))
    parser.add_argument("--assets", type=Path, default=os.environ.get("GLINT_ASSETS", ROOT/"external"),
                        help="verified downloads and Wu inputs (default: external/)")
    parser.add_argument("--work", type=Path, default=ROOT/"work/gpu",
                        help="root of the output directories (default: work/gpu/)")
    parser.add_argument("--fetch", action="store_true", help="download missing assets from their publishers")
    parser.add_argument("--strict", action="store_true", help="require the paper's fingerprints")
    parser.add_argument("--all", action="store_true", help="run 32 camera frames for area or ibl")
    args = parser.parse_args()
    if args.all and args.case not in {"area", "ibl"}:
        parser.error("--all is for the area and ibl camera trajectories")
    cases = CASES if args.case in {"assets", "smoke"} else (args.case,)
    assets = args.assets.resolve()
    prepare(assets, cases, fetch=args.fetch)
    if args.case == "assets":
        return
    if sys.platform != "win32":
        parser.error("The GPU programs require Windows x64 and Direct3D 12.")
    for case in cases:
        dest = args.work.resolve()/case
        command = [sys.executable, "-B", GPU/case/"run.py", "--assets", assets, "--work", dest]
        if args.all:
            command.append("--all")
        if args.strict:
            command.append("--strict")
        if args.case == "smoke" and case == "panels":
            command.append("--quick")
        print(f"\nRendering {case} to {dest}", flush=True)
        subprocess.run(command, cwd=GPU, check=True)


if __name__ == "__main__":
    main()
