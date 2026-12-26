# CadenzaMIR: project state (2026-12-21)

A snapshot of where the project stands, to pick up work later without re-deriving context.

## What it does
Solo-piano transcription: audio (.wav/.mp3) → notes (pitch, start, stop, velocity) → named chords.

```
audio ─► ByteDance piano model (frozen, pre-trained) ─► candidate notes ─► phantom-note filter ─► notes ─► chords.py
```
- **ByteDance** (`piano_transcription_inference`, checkpoint `models/piano_note_pedal.pth`, not in git) proposes notes. It is never trained.
- **Filters** remove phantoms (overtones, neighbour leakage, blips). They can only remove notes, never add them. Three were trained on MAPS:
  - **Tuned rules:** `models/filter_settings_piano.json`, from `eval/tune_filters.py` (random search over 6 thresholds)
  - **Classifier:** `models/note_filter_piano.joblib`, from `eval/train_classifier.py` (gradient boosting on 13 per-note features, `features.py`)
  - **CNN:** `models/note_filter_piano.pt`, from `eval/train_cnn.py` (a constant-Q spectrogram patch around each note plus the same 13 features, `cnn_filter.py`)
- `pipeline.py::make_filter` applies one filter. `--filter auto` picks the CNN, then the classifier, then the tuned rules, then the hand defaults.

## Training results (done; the AWS instance is stopped)
MAPS `maps-full` split:
- **train:** 6 software pianos (AkPnBcht, AkPnBsdf, AkPnCGdD, AkPnStgb, SptkBGAm, SptkBGCl)
- **val:** StbgTGd2
- **test:** ENSTDkAm and ENSTDkCl (a real Disklavier)

Final test table (`logs/5_evaluate.log`, all test files):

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

## Piano checker web app (built, not yet committed)
Run `python server.py`, then open http://localhost:8000. The build is in `web/dist/web/browser`; rebuild with `npm run build` in `web/`.

- **`server.py`** (Python standard library only, binds to 127.0.0.1):
  - `GET /api/filters` lists the filters: cnn, learned, tuned, none, each with whether its model file exists.
  - `POST /api/transcribe?filter=<id>&name=<file>` takes the raw audio bytes as the body and returns `{filter, filterLabel, rawCount, notes, removed, chords}`.
  - ByteDance runs once per distinct file: the raw notes are cached in memory, keyed by the file's SHA-256, so switching filters is quick.
  - A lock serialises model use across threads.
  - It also serves the built app, and unknown paths fall back to `index.html`.
- **`web/`** (Angular 22, standalone components, plain CSS):
  - `app.ts/html/css`: upload, filter checkboxes (one active at a time, CNN by default, greyed if the model file is missing), status and errors, a kept/removed summary, a piano, Play/seek, toggles (Synth notes / Original audio / Show removed notes), a clickable chord list and the note list.
  - `api.service.ts`: `fetch` wrapper for the two endpoints.
  - `piano/`: 88 keys, `active` input (blue) and `removed` input (red).
  - `player.service.ts`: requestAnimationFrame clock. `setClock()` lets the original audio's `currentTime` drive the clock.
  - `synth.service.ts`: Web Audio triangle plus a sine overtone, one voice per sounding note.
  - `note.ts`: the `Note` type and the response checks.
  - `proxy.conf.json`: `npm start` (port 4200) forwards `/api` to port 8000 for front-end development.
- **Testing done:**
  - The API was tested end to end on `testmp3/2-5-1.mp3` for all 4 filters. The SPA fallback and the JS content type were checked.
  - `npx ng test --watch=false`: 10 pass. `python -m unittest discover tests`: 15 pass.
- **Not tested yet:** clicking through the UI in a real browser, including synth playback and original-audio sync.

## Local environment (Windows PC)
- Python 3.9 (Microsoft Store build: `pip install` always goes to the user site), torch 2.8 CPU, numpy 1.26.4, scikit-learn 1.6.1. Node 24, Angular CLI 22.2.3.
- **numpy compatibility:** the classifier was pickled with numpy 2 on AWS. `pipeline.py::_accept_numpy2_random_pickles` lets numpy 1.x load it, and the scores are identical. Don't upgrade numpy to 2: the installed matplotlib, which ByteDance imports, is built against numpy 1.

## Repo and git
- **GitHub:** `Jtrevena14/CadenzaMIR`, working branch `dev`. The local folder is still named `SheetCreator`.
- **Attribution:** no Claude co-author or attribution lines in commits or PRs.
- **Uncommitted:** all of the web app work above, plus this cleanup:
  - **Deleted:** `PLAN.md`, `AWSPlan.md`, `PIANO_VISUALIZER.md`, `web/README.md`, the browser copy of the hand filters (`web/src/app/filter-panel/`, `filters.ts`, `filters.spec.ts`), and the 22 tracked `.pyc` files.
  - **New:** `README.md`, `server.py`, `web/proxy.conf.json`, `web/src/app/api.service.ts`, and this file.
  - **`.gitignore`:** `models/*.pth`, `__pycache__/` and `*.pyc` are ignored.
  - **Kept:** `AWSInfo.md`, the owner's own notes.

## AWS (for retraining)
- **Runbook:** `AWS_TRAINING.md`.
- **Region:** us-east-1. The quota is 4 vCPU for G instances, so the instance type is g4dn.xlarge.
- **Resources:**
  - bucket `cadenzamir-maps-jt2026`: holds `MAPS/`, `cache/`, `models/` and `logs/`
  - IAM role `cadenzamir-ec2`, with inline S3 policy `cadenzamir-s3-access`
  - key pair `cadenzamir.pem`
- **Doc bug:** `AWS_TRAINING.md` and `AWSPlan.md` called the role `cadenzamir-s3`; the real role is `cadenzamir-ec2`. `AWSPlan.md` is now deleted, but `AWS_TRAINING.md` still needs the fix.
- **Lessons from the run:**
  - Use `python -u` (or `PYTHONUNBUFFERED=1`) with `| tee`, or output won't appear until the end.
  - Set `SHEETCREATOR_MAPS=/data/MAPS` in every shell.
  - `PYTHONWARNINGS="ignore:n_fft=:UserWarning"` silences harmless librosa warnings on short clips.
  - `fetch_maps.sh` once tried to unzip its own `.done` marker files. That's fixed.
  - `tune_filters` used to take hours because the hand filters were quadratic. It's now vectorised and runs trials in parallel.

## Known issues / next steps
1. **CNN threshold at the grid edge (0.05).** The best threshold may be lower. On `2-5-1.mp3` the CNN removes 6 of 29 notes and breaks the first Dm9 into "F4+E5", while the classifier removes 4. To fix: widen the threshold grid in `eval/train_classifier.py::best_threshold` (for example from 0.005) and re-pick the threshold on the val split. That needs the MAPS val patches, so it means the AWS instance.
2. Browser-test the web app (playback, sync, filter switching on long pieces).
3. Commit and push the web app and cleanup to `dev`.
4. Fix the role name in `AWS_TRAINING.md` (`cadenzamir-s3` → `cadenzamir-ec2`).
5. **Raise recall** (the ceiling for every filter): try ByteDance `onset_threshold` 0.3 → 0.2, then re-run the candidate pass and retrain.
6. **Close the gap to real pianos:** val is about 0.94 and test about 0.87. Training on real recordings (MAESTRO) would likely help the most.
7. `PREPROCESSING.md` still has "Results table: _to fill in_". Copy the table above into it.
