"""ONNX export: input `image` [B,1,64,W] float32 white=1, output `logits` [B,T,112] raw. fp32 (+ optional int8)."""
import numpy as np, torch


def export_onnx(model, path, alphabet=None, check_arrs=None, log=print):
    import onnxruntime as ort
    from .render import pad_batch
    model = model.eval().cpu()
    dummy = torch.from_numpy(np.ones((1, 1, 64, 256), np.float32))
    kw = dict(input_names=["image"], output_names=["logits"], opset_version=17,
              dynamic_axes={"image": {0: "batch", 3: "width"}, "logits": {0: "batch", 1: "frames"}})
    try:
        torch.onnx.export(model, (dummy,), str(path), dynamo=False, **kw)
    except TypeError:
        torch.onnx.export(model, (dummy,), str(path), **kw)
    s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    maxd = 0.0
    for a in (check_arrs or [np.random.default_rng(0).random((64, w)).astype(np.float32) for w in (97, 400, 733)]):
        x, _ = pad_batch([a])
        with torch.no_grad():
            ref = model(torch.from_numpy(x)).numpy()
        got = s.run(None, {"image": x})[0]
        maxd = max(maxd, float(np.abs(ref - got).max()))
    log(f"exported {path}  max|torch-ort| logits diff {maxd:.2e}")
    assert maxd < 1e-2, "exported ONNX disagrees with torch"
    return maxd


def try_int8(fp32_path, int8_path, log=print):
    """Best effort; never fails the run."""
    try:
        from onnxruntime.quantization import quantize_dynamic, QuantType
        quantize_dynamic(str(fp32_path), str(int8_path), weight_type=QuantType.QUInt8)
        log(f"int8 written: {int8_path}")
        return True
    except Exception as e:  # noqa
        log(f"int8 skipped: {type(e).__name__}: {e}")
        return False
