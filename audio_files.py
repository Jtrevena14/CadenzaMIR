"""The audio file types the app accepts, and conversion of those librosa can't read itself."""

import wave
from pathlib import Path

AUDIO_TYPES = (".wav", ".mp3", ".m4a")
# librosa reads .wav and .mp3 directly, but would need a separate ffmpeg install for these.
CONVERTED_TYPES = (".m4a",)


def readable_audio(path, out_dir):
    """Return a path librosa can read: `path` itself, or a .wav copy of it made in `out_dir`."""
    path = Path(path)
    if path.suffix.lower() not in CONVERTED_TYPES:
        return path
    out = Path(out_dir) / f"{path.stem}.wav"
    _decode_to_wav(path, out)
    return out


def _decode_to_wav(source, target):
    import av  # PyAV: its wheels include the ffmpeg decoders

    try:
        with av.open(str(source)) as container:
            if not container.streams.audio:
                raise ValueError(f"The {source.suffix} file has no audio track")
            stream = container.streams.audio[0]
            channels = 1 if stream.codec_context.channels == 1 else 2
            rate = stream.codec_context.sample_rate
            resampler = av.AudioResampler(format="s16", layout="mono" if channels == 1 else "stereo", rate=rate)
            with wave.open(str(target), "wb") as wav:
                wav.setnchannels(channels)
                wav.setsampwidth(2)
                wav.setframerate(rate)
                for frame in container.decode(stream):
                    for part in resampler.resample(frame):
                        wav.writeframes(part.to_ndarray().tobytes())
                for part in resampler.resample(None):
                    wav.writeframes(part.to_ndarray().tobytes())
    except av.FFmpegError as e:
        raise ValueError(f"Could not read the {source.suffix} file: {e.strerror}") from e
