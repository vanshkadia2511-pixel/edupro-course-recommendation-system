"""Run EduPro's public audit and report pipeline end to end."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(command: list[str]) -> None:
    print(f"Running: {' '.join(command)}")
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> None:
    venv_python = ROOT / ".venv" / "Scripts" / "python.exe"
    if venv_python.exists():
        python = str(venv_python)
    else:
        python = sys.executable
        print(
            f"Warning: {venv_python} not found; falling back to {python}",
            file=sys.stderr,
        )

    run([python, str(ROOT / "scripts" / "02_final_audit.py")])
    run([python, str(ROOT / "scripts" / "02_eda.py"), str(ROOT / "data" / "raw")])
    run([python, str(ROOT / "src" / "features.py")])
    run([python, str(ROOT / "src" / "modeling.py")])
    run([python, str(ROOT / "src" / "recommender.py")])
    run([python, str(ROOT / "scripts" / "03_generate_report.py")])
    print("EduPro reproduction pipeline completed.")


if __name__ == "__main__":
    main()
