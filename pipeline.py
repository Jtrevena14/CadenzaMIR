"""
Chooses and applies the phantom-note filter, so transcribe.py and the eval
scripts always process notes the same way.

Filter modes:
  none     raw backend output
  default  hand-set FilterSettings (see postprocess.py)
  tuned    FilterSettings found by eval/tune_filters.py
  learned  merge fragments, then the classifier from eval/train_classifier.py
  cnn      merge fragments, then the spectrogram CNN from eval/train_cnn.py (needs the audio),
           then join held notes that were reported as several (SUSTAIN_MERGE_GAP)
  auto     the first that exists for the backend: cnn, learned, tuned, else default

make_filter returns apply(notes, audio_path=None); only the cnn mode uses the audio.
"""

import json
from dataclasses import asdict, fields, replace
from pathlib import Path

from postprocess import FilterSettings, filter_notes, merge_fragments, merge_sustained

MODELS_DIR = Path(__file__).parent / "models"
FILTER_MODES = ("auto", "none", "default", "tuned", "learned", "cnn")

# After the CNN, same-pitch notes at most this many seconds apart (end to start) become one note.
# 0 or less turns the step off. Higher values also join more real, quickly repeated notes.
SUSTAIN_MERGE_GAP = 0.075
# Only join a note quieter than this fraction of the held note: a similar loudness suggests the
# key was really struck again. None joins every note within the gap.
SUSTAIN_MERGE_MAX_RATIO = 0.7


def tuned_settings_path(backend):
    return MODELS_DIR / f"filter_settings_{backend}.json"


def learned_model_path(backend):
    return MODELS_DIR / f"note_filter_{backend}.joblib"


def cnn_model_path(backend):
    return MODELS_DIR / f"note_filter_{backend}.pt"


def default_settings(backend):
    """
    Hand defaults. They were set on Basic Pitch output. The piano model skips the amplitude
    thresholds (its amplitude is velocity, a different scale) and merging (it detects onsets
    itself and leaves small gaps between real re-strikes, which merging would join).
    """
    if backend == "piano":
        return replace(FilterSettings(), merge_gap=0, min_amplitude=0, relative_amplitude=0)
    return FilterSettings()


def learned_merge_gap(backend):
    """The learned filter merges fragments first, the same way in training and at inference."""
    return default_settings(backend).merge_gap


def load_settings(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    names = {f.name for f in fields(FilterSettings)}
    return FilterSettings(**{k: v for k, v in data["settings"].items() if k in names})


def save_settings(path, settings, **metadata):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps({"settings": asdict(settings), **metadata}, indent=2), encoding="utf-8")


def _accept_numpy2_random_pickles():
    """
    Let numpy 1.x load random generators pickled by numpy 2.x (the AWS training instance).
    numpy 2 pickles the bit generator class itself where numpy 1 expects its name.
    """
    import numpy as np
    if int(np.__version__.split(".")[0]) >= 2:
        return
    import numpy.random._pickle as np_pickle
    if getattr(np_pickle, "_accepts_numpy2", False):
        return
    compat_classes = {}

    def bit_generator_ctor(bit_generator_name="MT19937"):
        # numpy 2 passes the class, and its state as (state, seed_sequence) instead of a dict.
        name = bit_generator_name.__name__ if isinstance(bit_generator_name, type) else bit_generator_name
        if name not in compat_classes:
            base = getattr(np.random, name)

            def __setstate__(self, state, _base=base):
                _base.__setstate__(self, state[0] if isinstance(state, tuple) else state)

            compat_classes[name] = type(name, (base,), {"__setstate__": __setstate__})
        return compat_classes[name]()

    def wrap(make, original):
        # numpy 2 passes the already-built bit generator where numpy 1 expects a name.
        def ctor(bit_generator_name="MT19937", bit_generator_ctor_arg=bit_generator_ctor):
            if isinstance(bit_generator_name, np.random.BitGenerator):
                return make(bit_generator_name)
            return original(bit_generator_name, bit_generator_ctor_arg)
        return ctor

    np_pickle.__generator_ctor = wrap(np.random.Generator, np_pickle.__generator_ctor)
    np_pickle.__randomstate_ctor = wrap(np.random.RandomState, np_pickle.__randomstate_ctor)
    np_pickle.__bit_generator_ctor = bit_generator_ctor
    np_pickle._accepts_numpy2 = True


def load_learned(path):
    import joblib
    from features import FEATURE_NAMES

    _accept_numpy2_random_pickles()
    bundle = joblib.load(path)
    if bundle["features"] != FEATURE_NAMES:
        raise ValueError(f"{path} was trained with different features; re-run eval/train_classifier.py")
    return bundle


def resolve_mode(mode, backend):
    """Turn 'auto' into the best filter available for this backend."""
    if mode != "auto":
        return mode
    if cnn_model_path(backend).exists():
        return "cnn"
    if learned_model_path(backend).exists():
        return "learned"
    if tuned_settings_path(backend).exists():
        return "tuned"
    return "default"


class CnnFilter:
    """
    The cnn mode in two steps: score() is slow and needs the audio, select() is instant. So
    the scores can be kept while the threshold or merge rule changes, with no retraining.
    """

    def __init__(self, backend, model_path=None):
        from cnn_filter import load_cnn

        self.path = Path(model_path) if model_path else cnn_model_path(backend)
        if not self.path.exists():
            raise FileNotFoundError(f"No CNN filter at {self.path}; run eval/train_cnn.py first")
        self.bundle = load_cnn(self.path)
        if self.bundle.get("backend") not in (None, backend):
            print(f"Warning: {self.path.name} was trained on '{self.bundle['backend']}' output, not '{backend}'")
        self.threshold = float(self.bundle["threshold"])  # picked in training

    def score(self, notes, audio_path):
        """Return [(note, score)] for the candidate notes."""
        from cnn_filter import cnn_scores

        gap = self.bundle["merge_gap"]
        candidates = merge_fragments(notes, gap) if gap > 0 else list(notes)
        return list(zip(candidates, cnn_scores(candidates, audio_path, self.bundle)))

    def select(self, scored, threshold=None, merge_max_ratio=SUSTAIN_MERGE_MAX_RATIO):
        """Keep the notes scoring at or above the threshold, then join held notes."""
        threshold = self.threshold if threshold is None else threshold
        kept = [note for note, score in scored if score >= threshold]
        if SUSTAIN_MERGE_GAP > 0:
            kept = merge_sustained(kept, SUSTAIN_MERGE_GAP, merge_max_ratio)
        return sorted(kept, key=lambda n: (n.start, n.midi))


def make_filter(mode, backend, settings=None, model_path=None):
    """
    Return (apply, description), where apply(notes) -> filtered notes.

    `settings` overrides the hand settings for 'default'/'tuned'; `model_path` overrides
    the model file for 'learned' and 'cnn'.
    """
    mode = resolve_mode(mode, backend)

    if mode == "none":
        return (lambda notes, audio_path=None: sorted(notes, key=lambda n: (n.start, n.midi))), "none (raw notes)"

    if mode == "cnn":
        cnn = CnnFilter(backend, model_path)

        def apply(notes, audio_path=None):
            if audio_path is None:
                raise ValueError("The cnn filter needs the audio file")
            return cnn.select(cnn.score(notes, audio_path))

        return apply, f"cnn ({cnn.path.name}, threshold {cnn.threshold:.2f})"

    if mode == "learned":
        from features import apply_learned_filter

        path = Path(model_path) if model_path else learned_model_path(backend)
        bundle = load_learned(path)
        if bundle.get("backend") not in (None, backend):
            print(f"Warning: {path.name} was trained on '{bundle['backend']}' output, not '{backend}'")

        merge_gap = bundle.get("merge_gap", learned_merge_gap(backend))

        def apply(notes, audio_path=None):
            merged = merge_fragments(notes, merge_gap) if merge_gap > 0 else list(notes)
            return sorted(apply_learned_filter(merged, bundle), key=lambda n: (n.start, n.midi))

        return apply, f"learned ({path.name}, threshold {bundle['threshold']:.2f})"

    if settings is None:
        if mode == "tuned":
            path = tuned_settings_path(backend)
            if not path.exists():
                raise FileNotFoundError(f"No tuned settings at {path}; run eval/tune_filters.py first")
            settings = load_settings(path)
        else:
            settings = default_settings(backend)

    return (lambda notes, audio_path=None: filter_notes(notes, settings)[0]), f"{mode} {asdict(settings)}"
