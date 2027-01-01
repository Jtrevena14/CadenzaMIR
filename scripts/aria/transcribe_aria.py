"""
Transcribe audio files with aria-amt on Windows, in one process.

aria-amt's own job runner is Linux-only, so this calls its model, segmenting and stitching
functions directly, without modifying it. Several files run as one batch. Writes <stem>.mid each.

    <aria home>\\venv\\Scripts\\python transcribe_aria.py <aria home> <out dir> <audio file> [...]
"""
import logging
import queue
import random
import sys
import threading
import time
from pathlib import Path

import av
import numpy as np
import torch
import amt.inference.transcribe as T
from amt.audio import AudioTransform
from amt.config import load_model_config
from amt.inference.model import AmtEncoderDecoder, ModelConfig
from amt.tokenizer import AmtTokenizer
from amt.utils import _load_weight

RATE, CHUNK, STRIDE = 16000, 30 * 16000, 10 * 16000


def load_audio(path):
    with av.open(str(path)) as c:
        rs = av.AudioResampler(format="flt", layout="mono", rate=RATE)
        parts = [f.to_ndarray().ravel() for fr in c.decode(audio=0) for f in rs.resample(fr)]
        parts += [f.to_ndarray().ravel() for f in rs.resample(None)]
    return torch.from_numpy(np.concatenate(parts).astype(np.float32))


def segments(audio_path, **_):
    """30 s windows every 10 s, like amt.data.get_wav_segments. Each window yields notes up to
    its 20 s mark, so windows continue until 20 s before the padded end (short clips included)."""
    wav = load_audio(audio_path)
    total = max(-(-len(wav) // STRIDE) * STRIDE, 2 * STRIDE)
    # Faint noise (-60 dB) after the end, not zeros: on pure digital silence the model can loop
    # until it runs out of tokens, and then the whole window is lost.
    noise = torch.randn(total + STRIDE - len(wav), generator=torch.Generator().manual_seed(0)) * 1e-3
    wav = torch.cat([wav, noise])
    for start in range(0, total - 2 * STRIDE + 1, STRIDE):
        yield wav[start:start + CHUNK]


def main():
    home, out, paths = Path(sys.argv[1]), Path(sys.argv[2]), [Path(p) for p in sys.argv[3:]]
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    random.seed(0)
    T.get_wav_segments = segments
    # PyTorch reports bfloat16 on older cards that only emulate it, so always use float32.
    T.is_bf16_supported = lambda: False
    T.tqdm = lambda it, **_: it

    tokenizer = AmtTokenizer()
    config = ModelConfig(**load_model_config("medium-double"))
    config.set_vocab_size(tokenizer.vocab_size)
    model = AmtEncoderDecoder(config)
    state = _load_weight(ckpt_path=str(home / "weights" / "piano-medium-double-1.0.safetensors"))
    model.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in state.items()})
    model.decoder.setup_cache(batch_size=len(paths), max_seq_len=T.MAX_BLOCK_LEN, dtype=torch.float)
    model.cuda().eval()
    transform = AudioTransform().cuda()

    tasks, results, sequences, errors = queue.Queue(), {}, {}, {}

    def song(i):
        try:
            sequences[i] = T.transcribe_file(str(paths[i]), tasks, results, i, tokenizer)
        except Exception as e:
            errors[i] = repr(e)
            logging.exception("failed: %s", paths[i].name)

    started = time.time()
    threads = [threading.Thread(target=song, args=(i,), daemon=True) for i in range(len(paths))]
    for t in threads:
        t.start()
    waiting = {}
    step = 0
    while any(t.is_alive() for t in threads) or not tasks.empty():
        try:
            task, pid = tasks.get(timeout=0.05)
            waiting[pid] = task
        except queue.Empty:
            pass
        # Every song still running has handed in its next window: run them as one batch.
        if waiting and len(waiting) >= sum(t.is_alive() for t in threads):
            batch = [(task, pid) for pid, task in waiting.items()]
            waiting = {}
            real = len(batch)
            batch += [(batch[0][0], -1)] * (len(paths) - real)
            t0 = time.time()
            decoded = T.process_segments(batch, model, transform, tokenizer, logging.getLogger("amt"))
            step += 1
            logging.info("window %d: %d songs, %d tokens max, %.1fs, %.1f GB", step, real,
                         max(map(len, decoded)), time.time() - t0, torch.cuda.max_memory_allocated() / 1e9)
            for seq, (_, pid) in zip(decoded, batch):
                if pid != -1:
                    results[pid] = seq
    print(f"model time {time.time() - started:.0f}s")

    for i, path in enumerate(paths):
        if i not in sequences:
            print(f"FAILED {path.name}: {errors.get(i)}")
            continue
        seq = sequences[i]
        last = max((tok[1] for tok in seq if isinstance(tok, tuple) and tok[0] == "onset"), default=0)
        if last <= 0:
            errors[i] = "no notes found"
            print(f"FAILED {path.name}: no notes found")
            continue
        mid = tokenizer.detokenize(tokenized_seq=seq, len_ms=last)
        mid.remove_redundant_pedals()
        mid.to_midi().save(str(out / f"{path.stem}.mid"))
        print(f"{path.stem}: {len(mid.note_msgs)} notes, last at {last / 1000:.1f}s")
    if errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
