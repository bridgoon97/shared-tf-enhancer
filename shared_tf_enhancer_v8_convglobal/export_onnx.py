"""导出 V8ConvGlobal 单帧静态 ONNX，并用 ORT 对比整段训练路径与连续 31 帧状态传递。"""
from dataclasses import asdict
from pathlib import Path
import argparse
import json
import numpy as np
import onnx
import onnxruntime as ort
import torch
from .model import Config, FrameExport, SharedTFEnhancerV8ConvGlobal, fold_bn, load_config


def export(config, out_dir, checkpoint=None):
    torch.set_num_threads(1)
    torch.manual_seed(29)
    model = SharedTFEnhancerV8ConvGlobal(config)
    if checkpoint:
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if ckpt.get("architecture") != "V8ConvGlobal":
            raise ValueError("checkpoint 必须标记 architecture=V8ConvGlobal")
        cfg_dict = asdict(config)
        ckpt_cfg = dict(ckpt["config"])
        if isinstance(ckpt_cfg.get("global_after_blocks"), list):
            ckpt_cfg["global_after_blocks"] = tuple(ckpt_cfg["global_after_blocks"])
        if ckpt_cfg != cfg_dict:
            raise ValueError("checkpoint 配置与 YAML 不同，禁止静默加载")
        model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    deployed = FrameExport(fold_bn(model)).eval()
    folder = Path(out_dir)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "stage2_v8_convglobal_frame.onnx"
    x = torch.randn(1, 2 * config.num_mics, 256, 1)
    torch.onnx.export(
        deployed,
        (x, model.initial_state()),
        str(path),
        input_names=["spec_frame", "state"],
        output_names=["enh_frame", "state_next"],
        opset_version=17,
        dynamo=False,
        do_constant_folding=True,
    )
    graph = onnx.load(path)
    onnx.checker.check_model(graph)
    forbidden = {"Loop", "Scan", "SequenceConstruct", "SequenceAt", "BatchNormalization", "LayerNormalization"}
    found = sorted({n.op_type for n in graph.graph.node} & forbidden)
    if found:
        raise AssertionError(f"静态图出现禁用算子: {found}")
    inferred = onnx.shape_inference.infer_shapes(graph, strict_mode=True).graph
    dims = {
        v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
        for v in [*inferred.input, *inferred.value_info, *inferred.output]
    }
    for node in inferred.node:
        if node.op_type in ("GRU", "LSTM", "RNN"):
            shape = dims.get(node.input[0])
            if not shape or shape[0] != 1:
                raise AssertionError(f"{node.op_type} 节点 {node.name} 出现 seq_len>1")
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    sample = torch.randn(1, config.num_mics, 2, 256, 31)
    initial = torch.randn_like(model.initial_state()) * 0.1
    with torch.no_grad():
        reference, final_state = model(sample, initial)
    state = initial.numpy()
    outputs = []
    for i in range(sample.shape[-1]):
        frame = sample[..., i : i + 1].reshape(1, 2 * config.num_mics, 256, 1).numpy()
        y, state = sess.run(None, {"spec_frame": frame, "state": state})
        outputs.append(y)
    actual = np.concatenate(outputs, axis=-1)
    np.testing.assert_allclose(actual, reference.numpy(), atol=1e-5, rtol=1e-4)
    np.testing.assert_allclose(state, final_state.numpy(), atol=1e-5, rtol=1e-4)
    report = {
        "权重来源": "训练 checkpoint" if checkpoint else "随机初始化，仅验证结构与数值",
        "架构": "V8ConvGlobal",
        "配置": asdict(config),
        "ONNX节点数": len(graph.graph.node),
        "输入": {v.name: v.shape for v in sess.get_inputs()},
        "输出最大绝对误差": float(np.max(np.abs(actual - reference.numpy()))),
        "验证": "31 帧连续状态反馈对比原生整段前向通过；零动态 shape；零 seq_len>1 GRU",
    }
    (folder / "导出验证.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    from .resource_audit import audit

    budget = audit(path, config)
    budget.update(
        {
            "可训练参数量": sum(p.numel() for p in model.parameters()),
            "BN折叠后参数量": sum(p.numel() for p in deployed.model.parameters()),
            "指令预留来源": "沿用V6旧图预留（223节点基准），实际指令与task待供应商重算",
        }
    )
    (folder / "资源预算.json").write_text(json.dumps(budget, ensure_ascii=False, indent=2), encoding="utf-8")
    if not budget["规划内存预算通过"]:
        raise RuntimeError("规划内存超预算，请检查资源报告")
    return path


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="导出 V8ConvGlobal 固定单帧图")
    p.add_argument("--config")
    p.add_argument("--checkpoint")
    p.add_argument("--out", default="shared_tf_enhancer_v8_convglobal/artifacts")
    a = p.parse_args()
    export(load_config(a.config), a.out, a.checkpoint)
