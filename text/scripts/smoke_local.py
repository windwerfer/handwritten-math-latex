"""CPU smoke: ONNX->torch weight load check (8 ScaDS test lines) + a few real training steps on tiny data + export.
Run: /workspace/text-htr-train/.venv/bin/python scripts/smoke_local.py   (see README for installing the venv)."""
import sys, tempfile
from pathlib import Path
root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src"))
from texthtr import smoke, train

model, sp, so, mism, md = smoke.run(root, n=8, threads=4)
out = tempfile.mkdtemp(prefix="smoke_")
s = train.main(["--data-root", str(root), "--out", out, "--limit", "8", "--epochs", "1", "--epoch-size", "64", "--bs", "8",
                "--workers", "0", "--log-every", "2", "--val-every", "4", "--max-steps", "4", "--no-final-eval", "--device", "cpu"])
print("training step OK; outputs:", sorted(p.name for p in Path(out).iterdir()))
