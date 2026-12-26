# CadenzaMIR: project state (2026-12-25)

A snapshot of where the project stands, to pick up work later without re-deriving context.

## What it does
Solo-piano transcription: audio (.wav/.mp3/.m4a) → notes (pitch, start, stop, velocity) → named chords.

```
audio ─► ByteDance piano model (frozen, pre-trained) ─► candidate notes ─► phantom-note filter ─► held-note merge (CNN only) ─► notes ─► chords.py
```
- **ByteDance** (`piano_transcription_inference`, checkpoint `models/piano_note_pedal.pth`, not in git) proposes notes. It is never trained.
- **Filters** remove phantoms (overtones, neighbour leakage, blips). They can only remove notes, never add them. Three were trained on MAPS:
  - **Tuned rules:** `models/filter_settings_piano.json`, from `eval/tune_filters.py` (random search over 6 thresholds)
  - **Classifier:** `models/note_filter_piano.joblib`, from `eval/train_classifier.py` (gradient boosting on 13 per-note features, `features.py`)
  - **CNN:** `models/note_filter_piano.pt`, from `eval/train_cnn.py` (a constant-Q spectrogram patch around each note plus the same 13 features, `cnn_filter.py`)
- **Held-note merge:** runs after the CNN only. See "Current focus" below.
- `pipeline.py::make_filter` applies one filter. `--filter auto` picks the CNN, then the classifier, then the tuned rules, then the hand defaults.

## Training results (done; the AWS instance is stopped)
MAPS `maps-full` split:
- **train:** 6 software pianos (AkPnBcht, AkPnBsdf, AkPnCGdD, AkPnStgb, SptkBGAm, SptkBGCl)
- **val:** StbgTGd2
- **test:** ENSTDkAm and ENSTDkCl (a real Disklavier)

Final test table (`logs/5_evaluate.log`, all test files). The CNN row is from **before** the held-note merge was added; it has not been re-scored since:

| Filter | P | R | F1 | Exact chords |
|---|---|---|---|---|
| none | 0.802 | 0.865 | 0.832 | 0.245 |
| default | 0.829 | 0.771 | 0.799 | 0.284 |
| tuned | 0.837 | 0.855 | 0.846 | 0.308 |
| learned (classifier) | 0.857 | 0.860 | 0.859 | 0.332 |
| **cnn** | **0.887** | 0.856 | **0.871** | **0.389** |

- Recall is capped by ByteDance at 0.865, so a perfect filter would reach F1 ≈ 0.928. The CNN closes about 41% of the gap from `none`.
- **Tuned rules found:** only the overtone rule (`harmonic_ratio` 0.981, `onset_tolerance` 0.016) and `min_amplitude` 0.02. Every other rule is off.
- **Classifier:** gradient boosting won over logistic regression. Keep threshold 0.21.
- **CNN keep threshold:** 0.05, which is the **lower edge** of the 0.05–0.95 search grid (see Known issues).

## Current focus: settings that work for most recordings
**Goal:** keep tweaking the filter and merge settings until one setup is good for most applications.

**Current defaults (chosen by the owner by ear, 2026-12-25, "for now"):** CNN filter, keep threshold **0.05**, held-note merge within **75 ms** only if the second note is under **70%** as loud (the "quiet merge"). Same in the web app and `transcribe.py`.

### Held-note merge
- **Problem (owner's observation):** the CNN output often has a second note of the same pitch right after the first, where the recording just sustains. The CNN doesn't create these: ByteDance reports them and the CNN keeps them.
- **What they look like:** the second note starts about 5–15 ms after the first one *ends*, but usually 170 ms or more after it *starts*. So the gap is measured end to start.
- **Rule:** a same-pitch note starting at most 75 ms after the previous one ends is joined to it if it is under 70% as loud. The result keeps the first note's loudness. Code: `postprocess.py::merge_sustained`; settings `SUSTAIN_MERGE_GAP = 0.075` and `SUSTAIN_MERGE_MAX_RATIO = 0.7` in `pipeline.py`. It applies in the web app, `transcribe.py` and `eval/evaluate.py`.
- **Weakness:** ByteDance leaves the same small gaps between real repeated notes, so the gap alone can't tell them apart. That is why the loudness condition was added. It can still miss a false repeat in very soft playing, where the copy is about as loud as the real note.

### The two CNN buttons in the web app
| Button | Filter id | Merge rule |
|---|---|---|
| CNN weights (default) | `cnn` | the quiet merge: within 75 ms **and** under 70% as loud |
| CNN, merge all (test) | `cnn-merge-all` | everything within 75 ms (`MERGE_MAX_RATIO` in `server.py`) |

History: merge-all came first and was the default. The quiet merge was added as a test button ("CNN, merge quiet only", `cnn-quiet-merge`), won the listening tests, and became the default. Merge-all stays only for comparison, in the web app only; removal steps are in the comment above `MERGE_MAX_RATIO`.

### CNN threshold slider in the web app
- Changes the CNN's keep threshold without retraining: the CNN scores each song once, then the cutoff and merge are re-applied instantly. Range 0 to 0.95, logarithmic; the trained value is 0.05. It isn't saved, and `transcribe.py` still uses 0.05.
- The note list shows each note's CNN score. At 0 the CNN removes nothing, but the merge still runs, so it isn't identical to "No filter".
- **Code:** `pipeline.py::CnnFilter` (`score()` then `select()`), `&threshold=` on `/api/transcribe`, `web/src/app/threshold.ts`.
- **Status:** the owner tested it by ear and 0.05 with the quiet merge worked best, on the mp3s and on the SatinDoll voice memo. More recordings are coming.

### Note counts on `testmp3/`
| Song | Raw ByteDance | CNN, no merge | CNN, merge all | CNN, quiet merge (default) |
|---|---|---|---|---|
| 2-5-1 | 29 | 23 | 21 | 23 |
| ArtTatum | 107 | 91 | 85 | 91 |
| JazzChords | 56 | 54 | 51 | 54 |
| JazzLick | 89 | 77 | 59 | 62 |
| JazzMelody | 65 | 48 | 46 | 48 |
| ModernClassical | 85 | 85 | 79 | 85 |
| My Foolish Heart | 298 | 228 | 122 | 222 |
| SatinDoll (.m4a) | 380 | 258 | 239 | 258 |
| SweetJazz | 108 | 89 | 82 | 82 |
| TigerRag | 796 | 747 | 699 | 747 |

"My Foolish Heart" is `My Foolish Heart.mp3`. A second recording, `“My Foolish Heart” Bill Evans.mp3`, was added later and isn't in these numbers.

### What we know so far
- **Owner's listening verdict:** on My Foolish Heart the **raw ByteDance notes are perfect**. On most other recordings the raw notes are not very good and need filtering.
- **Phone voice memos work well:** on `SatinDoll.m4a` the CNN removes 122 of 380 raw notes (32%, the most of any test song), and the owner confirms a great many of them really were phantoms. So a high removal rate isn't a bad sign by itself.
- **My Foolish Heart is very quiet:** median velocity of the kept notes is 0.29, against 0.36–0.70 for the other songs. The CNN removes 70 of its 298 raw notes (23%). If raw is right, those are real notes wrongly removed, and the merge-all rule then joins 106 more.
- **Its repeats are probably real:** several left-hand notes repeat together about every 0.94 s at similar loudness. Merging everything drops the chord groups from 109 to 74; merging quiet only keeps 109.
- **Where the merge clearly helps:** JazzLick and SweetJazz, where most joins are a loud note followed by a much quieter copy (e.g. 0.65 → 0.24).
- **Notes the CNN removes** have a weak onset in every song (median onset strength 0.41–0.55, against 0.79–0.92 for kept notes) and are usually quieter.

### Ideas to try next
1. Keep checking the current defaults on new recordings, especially voice memos.
2. Try a lower CNN keep threshold only if new recordings need it: 0.05 has won every listening test so far. It is already the lowest value the search tried (Known issues 1).
3. Judge loudness relative to the recording instead of in absolute terms, so quiet pieces aren't penalised. As a CNN input this needs retraining.
4. Tune the 75 ms gap and the 0.7 ratio, and consider onset strength as a third merge condition.
5. Build a small set of the owner's recordings with listening verdicts, so each change is checked on all of them and not tuned to one song.
6. Re-score on MAPS with each merge rule. That needs the dataset, which is not on this PC.

## Piano checker web app
Run `python server.py`, then open http://localhost:8000. The build is in `web/dist/web/browser`; rebuild with `npm run build` in `web/`. Restart the server after any Python change.

- **`server.py`** (Python standard library only, binds to 127.0.0.1):
  - `GET /api/filters` lists the filters: cnn, cnn-merge-all, learned, tuned, none, each with whether its model file exists.
  - `POST /api/transcribe?filter=<id>&name=<file>[&threshold=<0-1>]` takes the raw audio bytes as the body and returns `{filter, filterLabel, threshold, defaultThreshold, rawCount, mergedCount, notes, removed, chords}`. Merged notes count in `mergedCount`, not in `removed`. Accepts .wav, .mp3 and .m4a.
  - ByteDance runs once per distinct file: the raw notes are cached in memory, keyed by the file's SHA-256, so switching filters is quick.
  - A lock serialises model use across threads.
  - It also serves the built app, and unknown paths fall back to `index.html`.
- **`audio_files.py`:** the accepted file types. Converts .m4a (the owner's phone voice memos) to a temporary WAV with PyAV (`av` in `requirements.txt`), for both `server.py` and `transcribe.py`.
- **`web/`** (Angular 22, standalone components, plain CSS), redesigned 2026-12-25 as a dark, Synthesia-style player:
  - `app.ts/html/css`: file picker and drag and drop, filter buttons (one active at a time, CNN by default), large current-chord display, Play/seek, Space to play or pause, toggles (Piano / Original audio / Removed notes), chord strip, and a collapsible note list with the kept/removed/merged counts.
  - `note-roll/`: canvas with the falling notes, 3 s from top to keys. Brightness, glow and sparks follow loudness; removed notes are red outlines. Sparks are computed from the clock, so pausing and seeking just work.
  - `piano/`: 88 keys. `keys.ts` holds the geometry shared with `note-roll`, so notes and keys line up.
  - `note-list/`: the note rows, rendered only while the list is open.
  - `synth.service.ts`: sampled grand piano. Loads only the samples a song needs, schedules notes 0.12 s ahead, adds light reverb and a limiter. Volume is velocity², which follows the original recordings well (correlation 0.94 on ModernClassical, 0.98 on 2-5-1).
  - `public/piano/`: 90 mp3s, 16 MB. Salamander Grand Piano by Alexander Holm, 3 of its 16 loudness layers (soft, medium, loud), files named by MIDI number. **CC BY 3.0: keep the footer credit and `LICENSE.txt`.**
  - `player.service.ts`: requestAnimationFrame clock. `setClock()` lets the original audio's `currentTime` drive the clock.
  - `api.service.ts`: `fetch` wrapper for the two endpoints. `note.ts`: the `Note` type, the response checks and the loudness helpers.
  - `proxy.conf.json`: `npm start` (port 4200) forwards `/api` to port 8000 for front-end development.
- **Testing done:**
  - `npx ng test --watch=false`: 15 pass. `python -m unittest discover tests`: 24 pass.
  - Driven in headless Edge with ModernClassical and 2-5-1: playback, pause, seek, Space, filter switching, original audio, and a narrow window. No page errors. Later also the threshold slider during playback (My Foolish Heart) and .m4a loading and playback with the original audio (SatinDoll; its timing matches the browser's decoding exactly).
- **Not tested yet:** drag and drop, and playback of a long piece in the browser.
- **Known limit:** `backends.py` ignores the sustain-pedal events ByteDance detects, so heavily pedalled pieces can sound drier than the original.

## Local environment (Windows PC)
- Python 3.9 (Microsoft Store build: `pip install` always goes to the user site), torch 2.8 CPU, numpy 1.26.4, scikit-learn 1.6.1. Node 24, Angular CLI 22.2.3.
- **numpy compatibility:** the classifier was pickled with numpy 2 on AWS. `pipeline.py::_accept_numpy2_random_pickles` lets numpy 1.x load it, and the scores are identical. Don't upgrade numpy to 2: the installed matplotlib, which ByteDance imports, is built against numpy 1.

## Repo and git
- **GitHub:** `Jtrevena14/CadenzaMIR`, working branch `dev`. The local folder is still named `SheetCreator`.
- **Attribution:** no Claude co-author or attribution lines in commits or PRs.
- **Committed to `dev`:** everything described here, including the held-note merge, the threshold slider and .m4a support.
- **Not in git:** the test recording `“My Foolish Heart” Bill Evans.mp3` in `testmp3/`.
- **Kept:** `AWSInfo.md`, the owner's own notes.

## AWS (for retraining)
- **Runbook:** `AWS_TRAINING.md`.
- **Region:** us-east-1. The quota is 4 vCPU for G instances, so the instance type is g4dn.xlarge.
- **Resources:**
  - bucket `cadenzamir-maps-jt2026`: holds `MAPS/`, `cache/`, `models/` and `logs/`
  - IAM role `cadenzamir-ec2`, with inline S3 policy `cadenzamir-s3-access`
  - key pair `cadenzamir.pem`
- **Doc bug:** `AWS_TRAINING.md` and `AWSPlan.md` called the role `cadenzamir-s3`; the real role is `cadenzamir-ec2`. `AWSPlan.md` is now deleted, but `AWS_TRAINING.md` and `AWSInfo.md` still need the fix.
- **Lessons from the run:**
  - Use `python -u` (or `PYTHONUNBUFFERED=1`) with `| tee`, or output won't appear until the end.
  - Set `SHEETCREATOR_MAPS=/data/MAPS` in every shell.
  - `PYTHONWARNINGS="ignore:n_fft=:UserWarning"` silences harmless librosa warnings on short clips.
  - `fetch_maps.sh` once tried to unzip its own `.done` marker files. That's fixed.
  - `tune_filters` used to take hours because the hand filters were quadratic. It's now vectorised and runs trials in parallel.

## Known issues / next steps
1. **CNN threshold at the grid edge (0.05).** The best threshold may be lower on MAPS, though by ear 0.05 has been best so far. On `2-5-1.mp3` the CNN removes 6 of 29 notes and breaks the first Dm9 into "F4+E5", while the classifier removes 4. To fix: widen the threshold grid in `eval/train_classifier.py::best_threshold` (for example from 0.005) and re-pick the threshold on the val split. That needs the MAPS val patches, so it means the AWS instance.
2. Converge on filter and merge settings that suit most recordings (see Current focus).
3. Push `dev` to GitHub if it is ahead of `origin/dev`.
4. Fix the role name in `AWS_TRAINING.md` and `AWSInfo.md` (`cadenzamir-s3` → `cadenzamir-ec2`).
5. **Raise recall** (the ceiling for every filter): try ByteDance `onset_threshold` 0.3 → 0.2, then re-run the candidate pass and retrain.
6. **Close the gap to real pianos:** val is about 0.94 and test about 0.87. Training on real recordings (MAESTRO) would likely help the most.
7. `PREPROCESSING.md` still has "Results table: _to fill in_". Copy the table above into it.
8. Pass ByteDance's sustain-pedal events through to the web app, for more realistic playback.
