# CadenzaMIR

Piano transcription. The web app removes other instruments with Demucs, then transcribes with aria-amt. The alternative, and what the command line uses, is ByteDance's pre-trained piano model followed by a filter trained on MAPS that removes phantom notes (overtones, leakage, blips). The notes are grouped into named chords.

## Piano checker (web app)

Upload a `.wav`, `.mp3` or `.m4a` (phone voice memos), pick a filter, and watch the notes fall onto a virtual piano as a sampled grand piano plays them, optionally alongside the original recording.

```powershell
cd web
npm install          # first time only
npm run build
cd ..
python server.py     # then open http://localhost:8000
```

- **Remove other instruments:** on by default. [Demucs](https://github.com/adefossez/demucs) removes drums, bass and vocals before transcribing, with any model. Guitar, horns and synths stay in. Turn it off if a solo recording is missing low notes. It runs from its own folder, `T:\demucs` (or `$env:CADENZA_DEMUCS_HOME`); the switch is greyed out if that is missing. See `separation.py`.
- **Filter checkboxes (dev):** CNN weights (`models/note_filter_piano.pt`), Classifier weights (`models/note_filter_piano.joblib`), Tuned rules (`models/filter_settings_piano.json`), or No filter. One is active at a time. A box is greyed out if its file is missing.
- **aria-amt (no filter):** the default, a different transcription model from ByteDance. If it isn't installed, CNN weights is selected instead. It runs on the GPU from its own folder, `T:\aria-amt` (or `$env:CADENZA_ARIA_HOME`), as a separate process, so the first run of a song takes from about 10 seconds to a couple of minutes, depending on its length. Its notes aren't filtered. See `aria.py`.
- **Held notes:** after the CNN, a same-pitch note starting at most 75 ms after the previous one ends is joined to it if it is under 70% as loud, because the model often reports a held note as several. Adjust `SUSTAIN_MERGE_GAP` and `SUSTAIN_MERGE_MAX_RATIO` in `pipeline.py`. The "CNN, merge all (test)" button skips the loudness condition, for comparison.
- **CNN keep threshold:** the CNN scores every note from 0 to 1, and notes scoring below the threshold are removed. Drag the slider to change it for this session (no retraining); the note list shows each note's score.
- **First run on a file with a ByteDance filter** transcribes it on the CPU, which can take a while for a long piece. The raw notes are cached while the server runs, so switching filters afterwards is quick.
- **Loudness:** each note's detected velocity sets how loud it sounds, which recorded layer (soft, medium or loud) plays it, and how bright it looks.
- **Removed notes** shows the notes the filter dropped, outlined in red.
- **Original audio** plays the recording in sync, to compare by ear with the piano.
- **Space** plays and pauses.
- **Piano sound:** Salamander Grand Piano by Alexander Holm, CC BY 3.0 (`web/public/piano/LICENSE.txt`).

To work on the front end with live reload, run `python server.py` and, in another terminal, `npm start` in `web/`, then open http://localhost:4200. The dev server forwards `/api` to port 8000 (`web/proxy.conf.json`).

## Command line

```powershell
python transcribe.py testmp3/2-5-1.mp3 --model piano                  # best available filter
python transcribe.py testmp3/2-5-1.mp3 --model piano --filter learned  # or cnn, tuned, none
```

## Setup

- Python packages: `pip install -r requirements.txt`
- The ByteDance checkpoint `models/piano_note_pedal.pth` (172 MB, not in git): download it with the `curl` command that `transcribe.py` prints when it's missing.

## Training

The filters were trained on the MAPS dataset on an AWS GPU instance. See `AWS_TRAINING.md` for the runbook and `PREPROCESSING.md` for the background. Results on the held-out real piano (MAPS Disklavier), note F1: none 0.832, tuned rules 0.846, classifier 0.859, CNN 0.871.
