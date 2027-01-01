#!/usr/bin/env python3
"""
Local web server for the piano checker: upload a .wav/.mp3/.m4a, get back the notes.

    python server.py            then open http://localhost:8000

POST /api/transcribe?filter=<mode>&name=<file name>[&separate=<0|1>][&threshold=<0-1>]   body: the raw audio bytes
    Transcribes with aria-amt (the default, no filter; see aria.py), or with ByteDance and the
    chosen filter. Returns the kept notes, the notes the filter removed, and the chord events.
    The raw notes are cached in memory, so each model runs once per distinct file.
    separate=1 removes drums, bass and vocals first (see separation.py); it is the default
    when Demucs is installed. `threshold` overrides the CNN's keep threshold.
GET  /api/filters
    The filter modes the UI can offer, whether each one's trained file exists, and whether
    other instruments can be removed.
GET  /*
    The built web app from web/dist/web/browser (run `npm run build` in web/ first).
    During front-end development, use `npm start` in web/ instead; it proxies /api here.
"""

import argparse
import hashlib
import json
import mimetypes
import tempfile
import threading
import traceback
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pretty_midi

from aria import ARIA_WEIGHTS, aria_available, transcribe_aria
from audio_files import AUDIO_TYPES, readable_audio
from backends import transcribe
from chords import find_chords
from pipeline import SUSTAIN_MERGE_MAX_RATIO, CnnFilter, cnn_model_path, learned_model_path, make_filter, tuned_settings_path
from separation import DEMUCS_HOME, separate_piano, separation_available

BACKEND = "piano"
ROOT = Path(__file__).resolve().parent
STATIC_DIR = ROOT / "web" / "dist" / "web" / "browser"
MAX_UPLOAD_BYTES = 200 * 1024 * 1024

# UI choice -> pipeline filter mode, the file it needs, and a label.
DEFAULT_FILTER = "aria-amt"
FILTERS = {
    "aria-amt": ("aria", ARIA_WEIGHTS, "aria-amt (no filter)"),
    "cnn": ("cnn", cnn_model_path(BACKEND), "CNN weights"),
    "cnn-merge-all": ("cnn", cnn_model_path(BACKEND), "CNN, merge all (test)"),
    "learned": ("learned", learned_model_path(BACKEND), "Classifier weights"),
    "tuned": ("tuned", tuned_settings_path(BACKEND), "Tuned rules"),
    "none": ("none", None, "No filter (raw ByteDance)"),
}

_upload_dir = Path(tempfile.mkdtemp(prefix="cadenzamir-"))
_audio_paths = {}  # sha256 of the audio -> path of a copy librosa can read
_piano_paths = {}  # audio path -> path of a copy without the other instruments
_stem_dir = None   # TemporaryDirectory for those copies, made on first use and deleted on exit
_raw_cache = {}   # audio path -> ByteDance's raw NoteEvents
_aria_cache = {}  # audio path -> aria-amt's NoteEvents
# For comparison: UI choices with their own SUSTAIN_MERGE_MAX_RATIO (None merges every close
# note). To remove it, delete this, its FILTERS entry and its use in run_transcription.
MERGE_MAX_RATIO = {"cnn-merge-all": None}

_filters = {}     # filter mode -> apply function (a CnnFilter for cnn), loaded on first use
_cnn_scores = {}  # audio path -> [(note, CNN score)], so moving the threshold is instant
_model_lock = threading.Lock()  # the ByteDance model and the filters are not shared between threads


def _note_json(note, scores):
    data = {
        "pitch": pretty_midi.note_number_to_name(note.midi),
        "midi": note.midi,
        "start": round(note.start, 3),
        "stop": round(note.stop, 3),
        "amplitude": round(note.amplitude, 3),
    }
    score = scores.get((note.midi, note.start))
    if score is not None:
        data["score"] = float(f"{score:.3g}")
    return data


def _audio_path(audio, name):
    """Save this audio the first time it is seen, and return its path."""
    digest = hashlib.sha256(audio).hexdigest()
    if digest not in _audio_paths:
        path = _upload_dir / f"{digest[:16]}{Path(name).suffix.lower()}"
        path.write_bytes(audio)
        _audio_paths[digest] = readable_audio(path, _upload_dir)
    return _audio_paths[digest]


def _piano_path(path):
    """The same audio without drums, bass and vocals, made only the first time per file."""
    global _stem_dir
    if path not in _piano_paths:
        if _stem_dir is None:
            # Next to Demucs, not in the system temp folder: these are large (about 20 MB a minute).
            parent = DEMUCS_HOME if DEMUCS_HOME.exists() else None
            _stem_dir = tempfile.TemporaryDirectory(prefix="cadenzamir-", dir=parent)
        _piano_paths[path] = separate_piano(path, Path(_stem_dir.name) / f"{path.stem}-piano.wav")
    return _piano_paths[path]


def _raw_notes(path, mode):
    """The model's raw notes (aria-amt's or ByteDance's), run only the first time per file."""
    cache = _aria_cache if mode == "aria" else _raw_cache
    if path not in cache:
        cache[path] = transcribe_aria(path) if mode == "aria" else transcribe(path, BACKEND)
    return cache[path]


def run_transcription(audio, name, choice, threshold=None, separated=False):
    mode, _path, label = FILTERS[choice]
    with _model_lock:
        path = _audio_path(audio, name)
        if separated:
            path = _piano_path(path)
        raw = _raw_notes(path, mode)
        if mode not in _filters:
            # aria-amt's notes are used as they are: the filters were trained on ByteDance's mistakes.
            _filters[mode] = CnnFilter(BACKEND) if mode == "cnn" else make_filter("none" if mode == "aria" else mode, BACKEND)[0]
        chosen = _filters[mode]
        scores, default_threshold = {}, None
        if mode == "cnn":
            if path not in _cnn_scores:
                _cnn_scores[path] = chosen.score(raw, path)
            scored = _cnn_scores[path]
            scores = {(n.midi, n.start): score for n, score in scored}
            default_threshold = chosen.threshold
            threshold = default_threshold if threshold is None else threshold
            kept = chosen.select(scored, threshold, MERGE_MAX_RATIO.get(choice, SUSTAIN_MERGE_MAX_RATIO))
        else:
            threshold = None
            kept = chosen(raw, path)

    kept_keys = {(n.midi, n.start) for n in kept}
    # Notes joined into a held one were not dropped by the filter, so they don't count as removed.
    joined_keys = {(n.midi, start) for n in kept for start in n.merged_starts}
    removed = [n for n in raw if (n.midi, n.start) not in kept_keys | joined_keys]
    chords = [
        {"start": round(c.start, 3), "name": c.name, "pitches": [pretty_midi.note_number_to_name(n.midi) for n in c.notes]}
        for c in find_chords(kept)
    ]
    return {
        "filter": choice,
        "filterLabel": label,
        "threshold": threshold,
        "defaultThreshold": default_threshold,
        "rawCount": len(raw),
        "mergedCount": len(joined_keys),
        "notes": [_note_json(n, scores) for n in kept],
        "removed": [_note_json(n, scores) for n in removed],
        "chords": chords,
    }


class Handler(BaseHTTPRequestHandler):
    server_version = "CadenzaMIR"

    def _send_json(self, status, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _error(self, status, message):
        self._send_json(status, {"error": message})

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/api/filters":
            self._send_json(HTTPStatus.OK, {
                "filters": [
                    {"id": choice, "label": label, "available": aria_available() if mode == "aria" else path is None or path.exists()}
                    for choice, (mode, path, label) in FILTERS.items()
                ],
                "separationAvailable": separation_available(),
            })
            return
        self._serve_static(url.path)

    def do_POST(self):
        url = urlparse(self.path)
        if url.path != "/api/transcribe":
            self._error(HTTPStatus.NOT_FOUND, "Unknown endpoint")
            return
        query = parse_qs(url.query)
        choice = query.get("filter", [DEFAULT_FILTER])[0]
        name = Path(query.get("name", ["audio.mp3"])[0]).name
        if choice not in FILTERS:
            self._error(HTTPStatus.BAD_REQUEST, f"Unknown filter '{choice}'. Choose from {list(FILTERS)}")
            return
        if Path(name).suffix.lower() not in AUDIO_TYPES:
            self._error(HTTPStatus.BAD_REQUEST, "Upload a .wav, .mp3 or .m4a file")
            return
        separate = query.get("separate", ["1" if separation_available() else "0"])[0]
        if separate not in ("0", "1"):
            self._error(HTTPStatus.BAD_REQUEST, "separate must be 0 or 1")
            return
        threshold = None
        if "threshold" in query:
            try:
                threshold = float(query["threshold"][0])
            except ValueError:
                threshold = -1
            if not 0 <= threshold <= 1:
                self._error(HTTPStatus.BAD_REQUEST, "threshold must be a number from 0 to 1")
                return
        length = int(self.headers.get("Content-Length") or 0)
        if not 0 < length <= MAX_UPLOAD_BYTES:
            self._error(HTTPStatus.BAD_REQUEST, "The file is empty or larger than 200 MB")
            return

        audio = self.rfile.read(length)
        try:
            result = run_transcription(audio, name, choice, threshold, separate == "1")
        except FileNotFoundError as e:
            self._error(HTTPStatus.CONFLICT, str(e))
            return
        except Exception as e:  # report the reason to the UI instead of dropping the connection
            traceback.print_exc()
            self._error(HTTPStatus.INTERNAL_SERVER_ERROR, f"Transcription failed: {e}")
            return
        self._send_json(HTTPStatus.OK, result)

    def _serve_static(self, url_path):
        if not STATIC_DIR.exists():
            self._error(HTTPStatus.NOT_FOUND, "Web app not built: run `npm run build` in web/, or use `npm start` there")
            return
        target = (STATIC_DIR / url_path.lstrip("/")).resolve()
        if STATIC_DIR not in target.parents and target != STATIC_DIR:
            self._error(HTTPStatus.NOT_FOUND, "Not found")
            return
        if not target.is_file():
            target = STATIC_DIR / "index.html"  # single-page app: unknown paths load the app
        body = target.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", mimetypes.guess_type(target.name)[0] or "application/octet-stream")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        if "/api/" in self.path:
            super().log_message(fmt, *args)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    mimetypes.add_type("text/javascript", ".js")
    mimetypes.add_type("text/css", ".css")
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"CadenzaMIR piano checker on http://localhost:{args.port}  (Ctrl-C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
