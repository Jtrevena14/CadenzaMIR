# CadenzaMIR

Solo-piano transcription. ByteDance's pre-trained piano model proposes notes, then a filter trained on MAPS removes phantom notes (overtones, leakage, blips). The notes are grouped into named chords.

## Piano checker (web app)

Upload a `.wav` or `.mp3`, pick a filter, and check the result on a virtual piano that plays the notes with a synth, optionally alongside the original recording.

```powershell
cd web
npm install          # first time only
npm run build
cd ..
python server.py     # then open http://localhost:8000
```

- **Filter checkboxes (dev):** CNN weights (`models/note_filter_piano.pt`), Classifier weights (`models/note_filter_piano.joblib`), Tuned rules (`models/filter_settings_piano.json`), or No filter. One is active at a time. A box is greyed out if its file is missing.
- **First run on a file** transcribes it with ByteDance on the CPU, which can take a while for a long piece. The raw notes are cached while the server runs, so switching filters afterwards is quick.
- **Show removed notes** lists the notes the filter dropped, and lights them red on the piano as they pass.
- **Original audio** plays the recording in sync, to compare by ear with the synth.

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
