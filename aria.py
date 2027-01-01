"""
aria-amt, a second piano transcription model (github.com/EleutherAI/aria-amt).

It needs Python 3.11+, CUDA and package versions that clash with this project's, so it lives in
its own folder and runs as a separate process (scripts/aria/transcribe_aria.py). That folder is
T:\\aria-amt, or $CADENZA_ARIA_HOME, and holds repo/, venv/ and weights/.
"""

import os
import subprocess
import tempfile
from pathlib import Path

import pretty_midi

from postprocess import NoteEvent

ARIA_HOME = Path(os.environ.get("CADENZA_ARIA_HOME") or "T:/aria-amt")
ARIA_WEIGHTS = ARIA_HOME / "weights" / "piano-medium-double-1.0.safetensors"
ARIA_PYTHON = ARIA_HOME / "venv" / "Scripts" / "python.exe"
WORKER = Path(__file__).resolve().parent / "scripts" / "aria" / "transcribe_aria.py"


def aria_available():
    return ARIA_WEIGHTS.exists() and ARIA_PYTHON.exists()


def notes_from_midi(path):
    """The notes of a MIDI file as NoteEvents, amplitude = velocity / 127."""
    midi = pretty_midi.PrettyMIDI(str(path))
    notes = [
        NoteEvent(start=n.start, stop=max(n.end, n.start + 0.001), midi=n.pitch, amplitude=n.velocity / 127)
        for instrument in midi.instruments for n in instrument.notes
    ]
    return sorted(notes, key=lambda n: (n.start, n.midi))


def transcribe_aria(audio_path):
    """Transcribe one audio file with aria-amt. Slow: it loads the model each time."""
    if not aria_available():
        raise FileNotFoundError(f"aria-amt is not installed in {ARIA_HOME}")
    with tempfile.TemporaryDirectory(prefix="cadenzamir-aria-") as out:
        env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
        run = subprocess.run(
            [str(ARIA_PYTHON), str(WORKER), str(ARIA_HOME), out, str(audio_path)],
            env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8", errors="replace",
        )
        for line in run.stdout.splitlines():
            if "Failed to" in line or "overflow" in line:
                print(f"aria-amt warning, some notes may be missing: {line}")
        midi = Path(out) / f"{Path(audio_path).stem}.mid"
        if run.returncode != 0 or not midi.exists():
            print(run.stdout)
            last_line = (run.stdout.strip().splitlines() or ["no output"])[-1]
            raise RuntimeError(f"aria-amt failed: {last_line}")
        return notes_from_midi(midi)
