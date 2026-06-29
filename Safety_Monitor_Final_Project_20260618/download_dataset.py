"""
download_dataset.py — Download a PPE dataset from Roboflow in YOLOv8 format.
MWANIKI CLEIN MWANGI | SCT213-C002-0034/2022 | JKUAT

Usage:
    python download_dataset.py --api_key YOUR_KEY \
                               --workspace workspace-slug \
                               --project ppe-detection \
                               --version 1

Get your free API key at: https://roboflow.com
"""

import argparse
import os
import shutil


def download(api_key: str, workspace: str, project: str,
             version: int, dest: str = "dataset"):
    try:
        from roboflow import Roboflow
    except ImportError:
        raise SystemExit(
            "roboflow package not installed. Run: pip install roboflow"
        )

    print(f"\n  Connecting to Roboflow …")
    rf      = Roboflow(api_key=api_key)
    proj    = rf.workspace(workspace).project(project)
    dataset = proj.version(version).download("yolov8")

    # Roboflow downloads to a folder named like "<project>-<version>"
    # Move it to the target destination if different
    downloaded_path = dataset.location
    if os.path.abspath(downloaded_path) != os.path.abspath(dest):
        if os.path.exists(dest):
            shutil.rmtree(dest)
        shutil.move(downloaded_path, dest)

    print(f"\n  Dataset ready at: {dest}")
    print(f"  Expected structure:")
    print(f"    {dest}/")
    print(f"    ├── data.yaml")
    print(f"    ├── train/images/")
    print(f"    ├── train/labels/")
    print(f"    ├── valid/images/")
    print(f"    ├── valid/labels/")
    print(f"    ├── test/images/")
    print(f"    └── test/labels/")
    print()

    # Quick sanity check
    yaml_path = os.path.join(dest, "data.yaml")
    if os.path.exists(yaml_path):
        print("  ✔  data.yaml found.")
    else:
        print("  ✘  data.yaml not found — check the downloaded folder manually.")


def parse_args():
    p = argparse.ArgumentParser(description="Download PPE dataset from Roboflow")
    p.add_argument("--api_key",   required=True,
                   help="Your Roboflow API key (free at roboflow.com)")
    p.add_argument("--workspace", required=True, help="Roboflow workspace slug")
    p.add_argument("--project",   required=True, help="Project slug")
    p.add_argument("--version",   default=1,     type=int)
    p.add_argument("--dest",      default="dataset", help="Destination folder")
    return vars(p.parse_args())


if __name__ == "__main__":
    download(**parse_args())
