"""Copy every initializer of the shipped v2 ONNX into DeHTR2 (conv order is graph order; LSTM gates iofc->ifgo)."""
import numpy as np
import onnx
import torch
from onnx import numpy_helper as nh


def _lstm_reorder(a, axis0):
    """ONNX gate order i,o,f,c  ->  PyTorch i,f,g(c),o. `a` has the 4*H gate block on axis `axis0`."""
    i, o, f, c = np.split(a, 4, axis=axis0)
    return np.concatenate([i, f, c, o], axis=axis0)


def load_onnx_weights(model, onnx_path, strict=True):
    g = onnx.load(str(onnx_path)).graph
    init = {i.name: nh.to_array(i).astype(np.float32) for i in g.initializer}
    used = set()

    def T(name):
        used.add(name)
        return torch.from_numpy(init[name].copy())

    # Conv weights/bias in graph (execution) order, keyed by node name
    convs = [n for n in g.node if n.op_type == "Conv"]
    mods = [model.conv1]
    for layer in (model.layer1, model.layer2, model.layer3):
        for b in layer:
            mods += [b.conv1, b.conv2]
            if b.downsample is not None:
                mods.append(b.downsample)
    mods.append(model.proj)
    # graph order of downsample vs conv2 differs from module order: match by node name instead
    by_name = {n.name: n for n in convs}
    names = {
        id(model.conv1): "/features/features.0/Conv",
        id(model.proj): "/features/features.7/features.7.0/Conv",
    }
    for li, layer in zip((4, 5, 6), (model.layer1, model.layer2, model.layer3)):
        for bi, b in enumerate(layer):
            p = f"/features/features.{li}/features.{li}.{bi}"
            names[id(b.conv1)] = p + "/conv1/Conv"
            names[id(b.conv2)] = p + "/conv2/Conv"
            if b.downsample is not None:
                names[id(b.downsample)] = p + "/downsample/downsample.0/Conv"
    assert len(mods) == len(convs), (len(mods), len(convs))
    with torch.no_grad():
        for m in mods:
            n = by_name[names[id(m)]]
            w, b = T(n.input[1]), T(n.input[2])
            assert m.weight.shape == w.shape, (names[id(m)], m.weight.shape, w.shape)
            m.weight.copy_(w); m.bias.copy_(b)
        lstms = [n for n in g.node if n.op_type == "LSTM"]
        assert len(lstms) == 3
        for m, n in zip(model.lstm, lstms):
            W, R, B = T(n.input[1]).numpy(), T(n.input[2]).numpy(), T(n.input[3]).numpy()
            H = 256
            for d, sfx in ((0, ""), (1, "_reverse")):
                getattr(m, "weight_ih_l0" + sfx).copy_(torch.from_numpy(_lstm_reorder(W[d], 0)))
                getattr(m, "weight_hh_l0" + sfx).copy_(torch.from_numpy(_lstm_reorder(R[d], 0)))
                getattr(m, "bias_ih_l0" + sfx).copy_(torch.from_numpy(_lstm_reorder(B[d, :4 * H], 0)))
                getattr(m, "bias_hh_l0" + sfx).copy_(torch.from_numpy(_lstm_reorder(B[d, 4 * H:], 0)))
        mm = [n for n in g.node if n.op_type == "MatMul"][0]
        model.classifier.weight.copy_(T(mm.input[1]).t())
        model.classifier.bias.copy_(T("classifier.bias"))
    if strict:
        missing = set(init) - used
        assert not missing, f"unused ONNX initializers: {missing}"
    return model
