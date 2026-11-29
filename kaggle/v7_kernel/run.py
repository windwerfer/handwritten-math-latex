# handwriter v7: hard-case oversampling from v5-best.
# Mine per-sample CER on official TRAIN inks only (never valid/test), then
# continue training with CER>0 humans weighted 3x (floor 1.0). Same mix as
# v5/v6. Conservative schedule (v6 overfit): lr 1e-5, 3 epochs, 5.0 h train
# cap, 8 h whole-session cap including mining. No ONNX.
import glob, os, shutil, subprocess, sys, tarfile, time

SMOKE = False
WEEKLY_LEFT_H = 22.03  # remaining at launch, 29 Nov 2026 morning Europe/Berlin
MARGIN_H = 0.50
SESSION_CAP_H = 8.00   # whole kernel including prep, mining, evals
MAX_TRAIN_H = 5.00     # ~3 epochs at ~92–95 min/epoch, plus slack
COLOR_MIX = 0.70
HUMAN_IMAGE_PROB = 0.40
LR = 1e-5
WARMUP = 300
EPOCHS = 3
HARD_MULT = 3.0
HARD_FLOOR = 1.0

def sh(c):
    print("+", c, flush=True); return subprocess.call(c, shell=True)

T0 = time.time()
sh("nvidia-smi -L; nproc; free -g; df -h /tmp /kaggle/working")
sh("pip install -q rapidfuzz huggingface_hub")
cands = glob.glob("/kaggle/input/**/v5best__config.json", recursive=True)
assert cands, "v5best not mounted: " + str(glob.glob("/kaggle/input/**", recursive=True)[:50])
src = os.path.dirname(cands[0]); print("dataset dir", src)
work = "/kaggle/working/handwriter"
os.makedirs(f"{work}/models/v5best", exist_ok=True)
for f in glob.glob(f"{src}/v5best__*"):
    shutil.copy(f, f"{work}/models/v5best/" + os.path.basename(f).split("__", 1)[1])
code = [p for p in glob.glob(src + "/**/code.tar.gz", recursive=True) if os.path.isfile(p)]
if code:
    tarfile.open(code[0]).extractall(work)
else:
    root = os.path.dirname(os.path.dirname(glob.glob(src + "/**/hw/ink.py", recursive=True)[0]))
    for d in ("hw", "scripts"):
        shutil.copytree(f"{root}/{d}", f"{work}/{d}", dirs_exist_ok=True)
assert os.path.exists(f"{work}/scripts/mine_hard_cases.py"), "stale code archive (need mine_hard_cases.py)"
os.chdir(work)

from huggingface_hub import HfApi, hf_hub_download
data = "/tmp/mathwriting"; os.makedirs(data, exist_ok=True)
repo = "deepcopy/MathWriting-human"
for f in HfApi().list_repo_files(repo, repo_type="dataset"):
    if f.endswith(".parquet"):
        p = hf_hub_download(repo, f, repo_type="dataset", local_dir="/tmp/hf")
        os.symlink(p, f"{data}/{os.path.basename(f)}")
print(f"[t] human parquet ready {time.time()-T0:.0f}s", flush=True)

sh("curl -sS -o /tmp/mw.tgz https://storage.googleapis.com/mathwriting_data/mathwriting-2024.tgz && ls -la /tmp/mw.tgz")
print(f"[t] tgz downloaded {time.time()-T0:.0f}s", flush=True)
rc = sh(f"{sys.executable} scripts/prep_inks.py --tgz /tmp/mw.tgz --out /tmp/inks "
        "--splits train synthetic valid test" + (" --limit 5000" if SMOKE else ""))
assert rc == 0, "prep_inks failed"
os.remove("/tmp/mw.tgz")
sh("ls -la /tmp/inks; free -g")
print(f"[t] inks packed {time.time()-T0:.0f}s", flush=True)

common = (f"{sys.executable} scripts/train.py --data {data} --model models/v5best --out /kaggle/working/run "
          f"--ink-dir /tmp/inks --synth-ratio 1.0 --human-image-prob {HUMAN_IMAGE_PROB} --aug-strength 1.0 "
          f"--color-strokes --color-mix {COLOR_MIX} --eval-plain-images "
          f"--batch-size 32 --eval-batch-size 128 --lr {LR} --workers 3 --max-len 256 --skip-zeroshot ")
if SMOKE:
    mine = (f"{sys.executable} scripts/mine_hard_cases.py --model models/v5best --data {data} "
            "--ink-dir /tmp/inks --ink-split train --color-strokes --limit 200 "
            "--out /kaggle/working/hard_train.csv --eval-batch-size 64")
    assert sh(mine) == 0, "mine_hard_cases failed"
    cmd = (common + f"--hard-weights /kaggle/working/hard_train.csv --hard-mult {HARD_MULT} --hard-floor {HARD_FLOOR} "
           "--train-limit 3000 --valid-limit 200 --test-limit 300 --epochs 2 --max-steps 120 --warmup 20 --beams 1 4")
else:
    g = sh(common.replace("/kaggle/working/run", "/kaggle/working/smoke") +
           "--train-limit 2000 --valid-limit 100 --test-limit 100 --epochs 1 --max-steps 40 --warmup 10 --beams 1 2 --no-save")
    assert g == 0, "smoke gate failed"
    print(f"[t] smoke gate passed {time.time()-T0:.0f}s", flush=True)
    mine = (f"{sys.executable} scripts/mine_hard_cases.py --model models/v5best --data {data} "
            "--ink-dir /tmp/inks --ink-split train --color-strokes "
            "--out /kaggle/working/hard_train.csv --eval-batch-size 128")
    assert sh(mine) == 0, "mine_hard_cases failed"
    print(f"[t] hard cases mined {time.time()-T0:.0f}s", flush=True)
    sh("wc -l /kaggle/working/hard_train.csv; ls -la /kaggle/working/hard_train.csv")
    elapsed_h = (time.time() - T0) / 3600
    eval_reserve_h = 0.35
    left_session = 11.2 - elapsed_h - eval_reserve_h
    left_weekly = WEEKLY_LEFT_H - elapsed_h - MARGIN_H - eval_reserve_h
    left_8h = SESSION_CAP_H - elapsed_h - eval_reserve_h
    budget = max(0.5, min(left_session, left_weekly, left_8h, MAX_TRAIN_H))
    print(f"[t] training budget {budget:.2f} h (weekly left at launch {WEEKLY_LEFT_H:.2f}h, "
          f"elapsed {elapsed_h:.2f}h, session cap {SESSION_CAP_H:.2f}h, max_train {MAX_TRAIN_H:.2f}h, "
          f"epochs {EPOCHS}, lr {LR}, warmup {WARMUP}, hard_mult {HARD_MULT}, floor {HARD_FLOOR}, "
          f"color_mix {COLOR_MIX}, p_img {HUMAN_IMAGE_PROB})", flush=True)
    cmd = (common + f"--hard-weights /kaggle/working/hard_train.csv --hard-mult {HARD_MULT} --hard-floor {HARD_FLOOR} "
           f"--valid-limit 2000 --epochs {EPOCHS} --warmup {WARMUP} "
           f"--time-budget-h {budget:.2f} --beams 1 4 --final-full-valid")
rc = sh(cmd)
print(f"[t] training+eval done {time.time()-T0:.0f}s rc={rc}", flush=True)
print(f"[t] all done {time.time()-T0:.0f}s (ONNX skipped)", flush=True)
shutil.rmtree(work, ignore_errors=True)
sys.exit(rc)
