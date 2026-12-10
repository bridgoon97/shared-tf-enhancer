"""导出 V7MagERB 单帧静态 ONNX，并用 ORT 对比整段训练路径与 31 帧连续状态传递。"""
from pathlib import Path
from dataclasses import asdict
import argparse
import json
import numpy as np
import torch
import onnx
import onnxruntime as ort
from .model import (
    load_config,
    SharedTFEnhancerV7MagERB,
    FrameExport,
    split_spec_to_inputs,
    fold_bn,
)


def strip_unused_gru_y_outputs(model_proto):
    graph = model_proto.graph
    consumed = {inp for n in graph.node for inp in n.input if inp}
    consumed.update(o.name for o in graph.output)
    removed = set()
    for n in graph.node:
        if n.op_type in ("GRU", "LSTM", "RNN") and len(n.output) >= 2:
            y_name = n.output[0]
            if y_name and y_name not in consumed:
                n.output[0] = ""
                removed.add(y_name)
    if removed:
        kept_vi = [vi for vi in graph.value_info if vi.name not in removed]
        del graph.value_info[:]
        graph.value_info.extend(kept_vi)
    return len(removed)


def export(
    config,
    out_dir,
    checkpoint=None,
    unfold_gru=False,
    opt_graph=True,
    output_high_mag_only=False,
):
    torch.set_num_threads(1)
    torch.manual_seed(29)
    model = SharedTFEnhancerV7MagERB(config)
    if checkpoint:
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if ckpt.get("architecture") != "V7MagERB":
            raise ValueError("checkpoint 必须标记 architecture=V7MagERB，禁止混载旧架构权重")
        ckpt_cfg = dict(ckpt["config"])
        if isinstance(ckpt_cfg.get("mag_mic_indices"), list):
            ckpt_cfg["mag_mic_indices"] = tuple(ckpt_cfg["mag_mic_indices"])
        if ckpt_cfg != asdict(config):
            raise ValueError("checkpoint 配置与 YAML 不同，禁止静默加载")
        model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    folded = fold_bn(model, fold_scale=(opt_graph and not unfold_gru)).eval()
    deployed = FrameExport(
        folded,
        unfold_gru=unfold_gru,
        use_freq_gemm=(opt_graph and not unfold_gru),
        output_high_mag_only=output_high_mag_only,
    ).eval()
    folder = Path(out_dir)
    folder.mkdir(parents=True, exist_ok=True)
    suffix = "_dsp_phase" if output_high_mag_only else ""
    xover_tag = f"{config.crossover_hz // 1000}k"
    tag = f"{xover_tag}_{config.high_output_mode}{suffix}"
    path = folder / f"stage2_v7_magerb_{tag}_frame.onnx"

    low_bins = config.low_bins
    high_bins = 256 - low_bins
    low_spec = torch.randn(1, 2 * config.num_mics, low_bins, 1)
    high_mag = torch.rand(1, config.num_mag_mics, high_bins, 1)
    high_ref_phase = torch.randn(1, 2, high_bins, 1)
    high_ref_phase = high_ref_phase / torch.linalg.vector_norm(high_ref_phase, dim=1, keepdim=True).clamp_min(1e-6)
    init_state = model.initial_state()

    if output_high_mag_only:
        export_args = (low_spec, high_mag, init_state)
        input_names = ["low_spec", "high_mag", "state"]
        output_names = ["low_spec_out", "high_mag_out", "state_next"]
    else:
        export_args = (low_spec, high_mag, high_ref_phase, init_state)
        input_names = ["low_spec", "high_mag", "high_ref_phase", "state"]
        output_names = ["enh_frame", "state_next"]

    torch.onnx.export(
        deployed,
        export_args,
        str(path),
        input_names=input_names,
        output_names=output_names,
        opset_version=17,
        dynamo=False,
        do_constant_folding=True,
    )
    graph = onnx.load(path)
    stripped_y = 0
    if not unfold_gru:
        stripped_y = strip_unused_gru_y_outputs(graph)
        if stripped_y:
            onnx.save(graph, str(path))
    onnx.checker.check_model(graph)

    ops = {n.op_type for n in graph.graph.node}
    forbidden = {"Loop", "Scan", "SequenceConstruct", "SequenceAt", "Sqrt", "Div", "Pow", "Exp", "Log"}
    found = sorted(ops & forbidden)
    if found:
        raise AssertionError(f"静态部署图出现不应有的动态控制流或非线性算子: {found}")

    inferred = onnx.shape_inference.infer_shapes(graph, strict_mode=True).graph
    dims = {
        v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
        for v in [*inferred.input, *inferred.value_info, *inferred.output]
    }
    gru_count = 0
    for node in inferred.node:
        if node.op_type in ("GRU", "LSTM", "RNN"):
            gru_count += 1
            shape = dims.get(node.input[0])
            if not shape or shape[0] != 1:
                raise AssertionError(
                    f"{node.op_type} 节点 {node.name} 的 seq_len={shape[0] if shape else '未知'}，"
                    "单帧部署图只允许 seq_len=1"
                )
    if not unfold_gru and gru_count != len(config.pattern):
        raise AssertionError(f"默认原生 GRU 模式应有 {len(config.pattern)} 个 GRU 节点，实得 {gru_count}")

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    sample_ri = torch.randn(1, config.num_mics, 2, 256, 31)
    low_s, high_m, high_p = split_spec_to_inputs(
        sample_ri,
        mag_mic_indices=config.mag_mic_indices,
        reference_mic=config.reference_mic,
        low_bins=config.low_bins,
    )
    initial = torch.randn_like(model.initial_state()) * 0.1
    with torch.no_grad():
        reference, final_state = model(sample_ri, initial)

    state = initial.numpy()
    outputs = []
    for i in range(sample_ri.shape[-1]):
        ls_i = low_s[..., i : i + 1].numpy()
        hm_i = high_m[..., i : i + 1].numpy()
        hp_i = high_p[..., i : i + 1].numpy()
        if output_high_mag_only:
            lo_y, hm_y, state = sess.run(None, {"low_spec": ls_i, "high_mag": hm_i, "state": state})
            y = np.concatenate((lo_y, hm_y * hp_i), axis=2)
        else:
            y, state = sess.run(
                None,
                {"low_spec": ls_i, "high_mag": hm_i, "high_ref_phase": hp_i, "state": state},
            )
        outputs.append(y)
    actual = np.concatenate(outputs, axis=-1)
    np.testing.assert_allclose(actual, reference.numpy(), atol=1e-5, rtol=1e-4)
    np.testing.assert_allclose(state, final_state.numpy(), atol=1e-5, rtol=1e-4)

    report = {
        "权重来源": "训练 checkpoint" if checkpoint else "随机初始化，仅验证结构与数值",
        "架构": "V7MagERB",
        "高频输出模式": config.high_output_mode,
        "相位复乘落点": "DSP 侧（NPU 输出 low_spec_out + high_mag_out）" if output_high_mag_only else "NPU 图内（输出完整 enh_frame）",
        "GRU导出模式": "手展开(unfold)" if unfold_gru else "原生GRU(seq_len=1,不拆开)",
        "图精简": "关闭" if (not opt_graph or unfold_gru) else f"opt1/2/3(ERB零转置+折scale+freq_Gemm)+置空{stripped_y}个未用GRU_Y",
        "配置": asdict(config),
        "ONNX节点数": len(graph.graph.node),
        "输入": {v.name: v.shape for v in sess.get_inputs()},
        "输出": {v.name: v.shape for v in sess.get_outputs()},
        "输出最大绝对误差": float(np.max(np.abs(actual - reference.numpy()))),
        "状态最大绝对误差": float(np.max(np.abs(state - final_state.numpy()))),
        "验证": "31 帧连续状态反馈对比原生 GRU 整段前向通过；零 Sqrt/Div/Exp/Log 算子；无动态 shape",
    }
    (folder / f"导出验证_{tag}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))

    from .resource_audit import audit

    budget = audit(path, config)
    budget.update(
        {
            "可训练参数量": sum(p.numel() for p in model.parameters()),
            "BN折叠后参数量": sum(p.numel() for p in deployed.model.parameters()),
            "指令预留来源": "沿用V6旧图预留，新图指令与task待供应商重算",
        }
    )
    (folder / f"资源预算_{tag}.json").write_text(
        json.dumps(budget, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if not budget["规划内存预算通过"]:
        raise RuntimeError("规划内存超预算，请检查资源报告")
    return path


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="导出 V7MagERB 单帧静态图（默认原生 GRU + 置空死Y + opt1/2/3）")
    p.add_argument("--config")
    p.add_argument("--checkpoint")
    p.add_argument("--out", default="shared_tf_enhancer_v7_magerb/artifacts")
    p.add_argument("--unfold-gru", action="store_true", help="回退旧版手展开 GRU 门")
    p.add_argument("--no-opt", action="store_true", help="关闭 opt2 残差缩放折叠与 opt3 freq Gemm 改写")
    p.add_argument(
        "--dsp-phase",
        action="store_true",
        help="将高频相位复乘留在 DSP 侧（NPU 输入不含 high_ref_phase，输出 low_spec_out + high_mag_out）",
    )
    a = p.parse_args()
    export(
        load_config(a.config),
        a.out,
        a.checkpoint,
        unfold_gru=a.unfold_gru,
        opt_graph=not a.no_opt,
        output_high_mag_only=a.dsp_phase,
    )
