"""Collect the files of the Hugging Face Space into one folder (spec 09).

Usage::

    uv run python scripts/build_hf_space.py            # -> outputs/hf_space/
    uv run hf upload <user>/<space> outputs/hf_space . --repo-type space

Only code, the committed results and the Space's own README are copied: no data, bundle,
notebook or secret. Nothing is uploaded by this script.
"""

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# source in this repository -> path in the Space
FILES = {
    "hf_space/README.md": "README.md",
    "docker/app.Dockerfile": "Dockerfile",
    "pyproject.toml": "pyproject.toml",
    "uv.lock": "uv.lock",
    ".streamlit/config.toml": ".streamlit/config.toml",
}
FOLDERS = ("src", "app", "results")
SKIPPED = shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store", "._*", ".env", "secrets.toml")
MARKER = ".hf-space-build"  # says that this script may replace the folder


def build(target: Path, root: Path = ROOT) -> list[str]:
    """Write the Space into ``target`` and return its files, relative to it.

    Raises:
        SystemExit: If ``target`` holds files this script didn't put there.
    """
    if target.exists() and any(target.iterdir()):
        if not (target / MARKER).is_file():
            raise SystemExit(f"{target} isn't empty and wasn't built by this script")
        shutil.rmtree(target)
    target.mkdir(parents=True, exist_ok=True)
    for source, name in FILES.items():
        (target / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / source, target / name)
    for folder in FOLDERS:
        shutil.copytree(root / folder, target / folder, ignore=SKIPPED)
    (target / MARKER).write_text("built by scripts/build_hf_space.py\n")
    return sorted(str(p.relative_to(target)) for p in target.rglob("*") if p.is_file())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "hf_space")
    args = parser.parse_args(argv)
    files = build(args.out)
    size = sum((args.out / name).stat().st_size for name in files)
    print(f"{len(files)} files, {size / 1e6:.1f} MB in {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
