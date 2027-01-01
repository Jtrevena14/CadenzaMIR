"""
Removes other instruments from a recording with Demucs, before it is transcribed.

Like aria-amt (see aria.py), Demucs has its own Python environment and runs as a separate process
(scripts/separation/separate_piano.py). Its folder is T:\\demucs, or $CADENZA_DEMUCS_HOME, and
holds venv/ and hf-home/ (the downloaded model).
"""

import os
import subprocess
from pathlib import Path

DEMUCS_HOME = Path(os.environ.get("CADENZA_DEMUCS_HOME") or "T:/demucs")
DEMUCS_PYTHON = DEMUCS_HOME / "venv" / "Scripts" / "python.exe"
DEMUCS_MODEL = DEMUCS_HOME / "hf-home" / "hub" / "models--adefossez--HTDemucs"
WORKER = Path(__file__).resolve().parent / "scripts" / "separation" / "separate_piano.py"


def separation_available():
    return DEMUCS_PYTHON.exists() and DEMUCS_MODEL.exists()


def separate_piano(audio_path, target):
    """Write `audio_path` without drums, bass and vocals to the .wav file `target`."""
    if not separation_available():
        raise FileNotFoundError(f"Demucs is not installed in {DEMUCS_HOME}")
    env = {
        **os.environ,
        "PYTHONIOENCODING": "utf-8",
        "HF_HOME": str(DEMUCS_HOME / "hf-home"),
        "HF_HUB_OFFLINE": "1",  # the model is already downloaded
    }
    run = subprocess.run(
        [str(DEMUCS_PYTHON), str(WORKER), str(audio_path), str(target)],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace",
    )
    if run.returncode != 0 or not Path(target).exists():
        print(run.stdout)
        last_line = (run.stdout.strip().splitlines() or ["no output"])[-1]
        raise RuntimeError(f"Removing other instruments failed: {last_line}")
    return Path(target)
