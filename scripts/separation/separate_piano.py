"""
Remove drums, bass and vocals from a recording with Demucs, leaving the piano.

    <demucs home>\\venv\\Scripts\\python separate_piano.py <audio file> <output .wav>

Writes the 4-stem model's "other" stem: everything that isn't drums, bass or vocals, so a guitar
or horn stays in. The 6-stem model has a piano stem, but it loses more of the piano.
"""
import random
import sys

import soundfile as sf
import torch
import torchaudio
from demucs.apply import apply_model
from demucs.pretrained import get_model


def main():
    source, target = sys.argv[1:3]
    random.seed(0)  # Demucs shifts its input by a random amount: keep results repeatable
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = get_model("htdemucs").to(device).eval()

    data, rate = sf.read(source, dtype="float32", always_2d=True)
    mix = torch.from_numpy(data.T)
    if rate != model.samplerate:
        mix = torchaudio.functional.resample(mix, rate, model.samplerate)
    mix = mix[:2] if mix.shape[0] >= 2 else mix.expand(2, -1)

    # Demucs expects a normalised mix; undo it on the stem.
    mono = mix.mean(0)
    mean, std = mono.mean(), mono.std() + 1e-8
    with torch.no_grad():
        stems = apply_model(model, ((mix - mean) / std)[None], device=device)[0]
    piano = stems[model.sources.index("other")].cpu() * std + mean
    # Float samples, so a stem that peaks over full scale doesn't clip.
    sf.write(target, piano.T.numpy(), model.samplerate, subtype="FLOAT")


if __name__ == "__main__":
    main()
