"""导出单帧 ONNX。T4p 的六通道特征在 DSP 侧准备。"""
from dataclasses import asdict
import json
from pathlib import Path

import onnx
import onnxruntime as ort
import torch
from torch import nn

from ..export_onnx import strip_unused_gru_y_outputs
from ..model import fold_bn, split_spec_to_inputs


class Frame(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = fold_bn(model, fold_scale=True)

    def forward(self, low, high, phase, state):
        return self.model._run(low, high, phase, state, single_frame=True)[:2]


@torch.no_grad()
def export(model, folder, sample=None):
    """训练后可传入真实归一化复谱 [1,2,2,256,31]。只在内网导出权重。"""
    if model.training or model.low_encoder.weight.device.type != "cpu":
        raise ValueError("请使用 CPU FP32 的 eval 模型")
    if sample is None:
        sample = torch.randn(1, 2, 2, 256, 31, generator=torch.Generator().manual_seed(29))
    if tuple(sample.shape) != (1, 2, 2, 256, 31):
        raise ValueError("需提供 31 帧单条复谱")
    low, high, phase = split_spec_to_inputs(sample, (0,), 0)
    inputs = (model.features(low), high, phase)
    names = ["low_features", "high_mag", "high_ref_phase", "state"]
    state = model.initial_state()
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    path = out / (model.arm + ".onnx")
    frame = Frame(model).eval()
    args = tuple(t[..., :1] for t in inputs) + (state,)
    torch.onnx.export(frame, args, str(path), input_names=names,
                      output_names=["enh_frame", "state_next"], opset_version=17, dynamo=False)
    graph = onnx.load(path)
    strip_unused_gru_y_outputs(graph)
    onnx.checker.check_model(graph)
    onnx.save(graph, path)
    ops = [n.op_type for n in graph.graph.node]
    forbidden = set(ops) & {"Loop", "Scan", "Sqrt", "Div", "Pow", "Exp", "Log", "If", "Attention"}
    if forbidden or ops.count("GRU") != 4 + int(model.arm == "GTG1"):
        raise AssertionError(f"图检查失败 {forbidden}, GRU={ops.count('GRU')}")
    inferred = onnx.shape_inference.infer_shapes(graph, strict_mode=True).graph
    dims = {v.name: v.type.tensor_type.shape.dim for v in [*inferred.input, *inferred.value_info]}
    for node in inferred.node:
        if node.op_type == "GRU" and dims[node.input[0]][0].dim_value != 1:
            raise AssertionError("GRU 序列长度必须为 1")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    reference, final = model(sample)
    ys = []
    for i in range(31):
        feed = {name: t[..., i:i+1].numpy() for name, t in zip(names, inputs)}
        y, new_state = session.run(None, dict(feed, state=state.numpy()))
        ys.append(torch.from_numpy(y))
        state = torch.from_numpy(new_state)
    actual = torch.cat(ys, dim=-1)
    for a, b in ((actual, reference), (state, final)):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4, equal_nan=False)
    report = dict(arm=model.arm, frames=31, state_elements=state.numel(),
                  calibration=asdict(model.calibration) if model.calibration else None,
                  folded_params=sum(p.numel() for p in frame.parameters()),
                  gru=ops.count("GRU"), output_error=(actual-reference).abs().max().item(),
                  state_error=(state-final).abs().max().item())
    path.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
