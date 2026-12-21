---

Phase A: Launch

In the EC2 console, click Launch instance and set:

┌─────────────────────────────────────────┬────────────────────────────────────────────────────────────────────┐
│                  Field                  │                               Set to                               │
├─────────────────────────────────────────┼────────────────────────────────────────────────────────────────────┤
│ Name                                    │ cadenzamir-training                                                │
├─────────────────────────────────────────┼────────────────────────────────────────────────────────────────────┤
│ AMI                                     │ Deep Learning OSS Nvidia Driver AMI GPU PyTorch 2.x (Ubuntu 22.04) │
├─────────────────────────────────────────┼────────────────────────────────────────────────────────────────────┤
│ Instance type                           │ g4dn.xlarge                                                        │
├─────────────────────────────────────────┼────────────────────────────────────────────────────────────────────┤
│ Key pair                                │ cadenzamir                                                         │
├─────────────────────────────────────────┼────────────────────────────────────────────────────────────────────┤
│ Network settings                        │ SSH (port 22) from My IP, Auto-assign public IP Enabled            │
├─────────────────────────────────────────┼────────────────────────────────────────────────────────────────────┤
│ Storage                                 │ 130 GiB gp3                                                        │
├─────────────────────────────────────────┼────────────────────────────────────────────────────────────────────┤
│ Advanced details → IAM instance profile │ cadenzamir-s3                                                      │
├─────────────────────────────────────────┼────────────────────────────────────────────────────────────────────┤
│ Purchasing option                       │ Leave unchecked (on-demand)                                        │
└─────────────────────────────────────────┴────────────────────────────────────────────────────────────────────┘

Wait for Running and 2/2 status checks passed, then copy the Public IPv4 DNS.

Phase B: Connect and set up (about 10 minutes)

From PowerShell on your PC:
ssh -i "$HOME\.ssh\cadenzamir.pem" ubuntu@<public-dns>
Type yes the first time it asks. Then, on the instance:
tmux
git clone -b dev https://github.com/Jtrevena14/CadenzaMIR.git ~/CadenzaMIR
bash ~/CadenzaMIR/scripts/aws/setup_instance.sh
It should end by showing a Tesla T4 and cuda True. Then check that the instance can reach your bucket:
aws s3 ls s3://cadenzamir-maps-jt2026
No output and no error means it works. AccessDenied means the IAM role or its policy is wrong.

tmux basics:
- Ctrl-b d detaches, leaving jobs running. tmux attach reconnects.
- Ctrl-b c opens a new window, and Ctrl-b n switches between windows.

Phase C: Download MAPS and back it up to S3 (about 30–60 minutes)

cat > ~/urls.txt <<'EOF'
https://zenodo.org/records/18160555/files/AkPnBcht.zip?download=1
https://zenodo.org/records/18160555/files/AkPnBsdf.zip?download=1
https://zenodo.org/records/18160555/files/AkPnCGdD.zip?download=1
https://zenodo.org/records/18160555/files/AkPnStgb.zip?download=1
https://zenodo.org/records/18160555/files/SptkBGAm.zip?download=1
https://zenodo.org/records/18160555/files/SptkBGCl.zip?download=1
https://zenodo.org/records/18160555/files/StbgTGd2.zip?download=1
https://zenodo.org/records/18160555/files/ENSTDkAm.zip?download=1
https://zenodo.org/records/18160555/files/ENSTDkCl.zip?download=1
EOF
cd ~/CadenzaMIR
bash scripts/aws/fetch_maps.sh ~/urls.txt s3://cadenzamir-maps-jt2026/MAPS
- Check after the first zip: run ls /data/MAPS/* and confirm you see MUS, RAND and UCHO folders.
- If it's interrupted: run the same command again. It skips finished zips and resumes partial downloads.
- Done when it prints the wav count and the S3 console shows a MAPS/ folder in your bucket.

Phase D: Get ByteDance's candidate notes

1. Prepare the shell. Do this every time you connect, before running any Python:
cd ~/CadenzaMIR
source scripts/aws/activate_env.sh
export SHEETCREATOR_MAPS=/data/MAPS
mkdir -p logs
2. Smoke test (3 files per piano and subset, a few minutes):
python -m eval.evaluate --backend piano --filter none default --split all --scheme maps-full --limit 3
It should print precision, recall and F1. Note the time per file, so you can estimate the full run.

3. Full pass. This is the longest step, likely several hours:
python -m eval.evaluate --backend piano --filter none default --split all --scheme maps-full 2>&1 | tee logs/1_transcribe.log
- Candidates are saved to ~/CadenzaMIR/data/cache/piano/<file>.json. If the run stops, rerun it and it continues where it left off.
- To monitor, open a second tmux window (Ctrl-b c) and use nvidia-smi (GPU busy?), df -h / (disk space) and ls data/cache/piano | wc -l (progress).

4. Back up the candidates to S3:
aws s3 sync data/cache s3://cadenzamir-maps-jt2026/cache

Phase E: Training (next session)

Prepare the shell as in Phase D, step 1, then run each step:
python -m eval.tune_filters     --backend piano --scheme maps-full 2>&1 | tee logs/2_tune.log
python -m eval.train_classifier --backend piano --scheme maps-full 2>&1 | tee logs/3_classifier.log
python -m eval.train_cnn        --backend piano --scheme maps-full --workers $(nproc) 2>&1 | tee logs/4_cnn.log
python -m eval.evaluate --backend piano --filter none default tuned learned cnn --split test --scheme maps-full 2>&1 | tee logs/5_evaluate.log
During train_cnn, watch free -h in a second tmux window. If swap fills up, rerun it with --subset UCHO MUS.

Back up the results:
aws s3 sync models s3://cadenzamir-maps-jt2026/models --exclude "*.pth"
aws s3 sync logs   s3://cadenzamir-maps-jt2026/logs

Phase F: Copy the results to your PC

In PowerShell:
cd "C:\Users\Jesse Trevena\Desktop\SheetCreator"
$k = "$HOME\.ssh\cadenzamir.pem"; $h = "ubuntu@<public-dns>"
scp -i $k "${h}:~/CadenzaMIR/models/note_filter_piano.pt" "${h}:~/CadenzaMIR/models/note_filter_piano.joblib" "${h}:~/CadenzaMIR/models/filter_settings_piano.json" models\
scp -i $k -r "${h}:~/CadenzaMIR/logs" .
python transcribe.py testmp3/2-5-1.mp3 --model piano

Between sessions

- Stop the instance from the console whenever it's idle. /data/MAPS, ~/CadenzaMIR and data/cache all survive a stop.
- When you start it again, the public DNS changes: copy the new one, reconnect, run tmux, and redo Phase D, step 1.
- Terminate the instance when the project is done. Everything important is backed up in S3. To rebuild on a new instance, run restore_maps.sh s3://cadenzamir-maps-jt2026/MAPS and aws s3 sync s3://cadenzamir-maps-jt2026/cache data/cache.
