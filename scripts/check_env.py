"""Print library versions, accelerator availability and PyG capability flags.

Usage: uv run python scripts/check_env.py
"""

from fblp.utils.env import format_report

if __name__ == "__main__":
    print(format_report())
