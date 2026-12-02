"""Run the shipped fp32 ONNX through OUR eval sets/renderers: should reproduce baseline CERs
(ScaDS test 8.25%, OnHW black_h64 12.67%, Thomas 11.43%). Validates the copied rendering/selection code."""
import sys, numpy as np
from pathlib import Path
import onnxruntime as ort
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from texthtr import evaluate as E
from texthtr.render import pad_batch
from texthtr.ctc import greedy_decode, score
from texthtr.model import load_alphabet

root = Path(__file__).resolve().parents[1]
alpha = load_alphabet(root / "models-ref/dehtr2_config.json")
so = ort.SessionOptions(); so.intra_op_num_threads = 8
s = ort.InferenceSession(str(root / "models-ref/dehtr2_model-fp32.onnx"), so, providers=["CPUExecutionProvider"])
sets = {"onhw_black_h64": E.onhw_set(root), "thomas_black_h64": E.thomas_set(root)[:3], "scads_test": E.scads_set(root, "test")}
res = {}
for k, (ids, refs, arrs) in sets.items():
    hyps = [greedy_decode(s.run(None, {"image": pad_batch([a])[0]})[0][0], alpha) for a in arrs]
    res[k] = score(list(zip(refs, hyps)))
print(E.table(res))
