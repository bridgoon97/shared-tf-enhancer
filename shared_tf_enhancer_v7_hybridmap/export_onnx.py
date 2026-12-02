"""导出单帧静态 ONNX，并用 ORT 对比整段训练路径与连续帧状态传递。"""
from pathlib import Path
from dataclasses import asdict
import argparse
import json
import numpy as np
import torch
import onnx
import onnxruntime as ort
from .model import Config, load_config, SharedTFEnhancerV7HybridMap, FrameExport, fold_bn


def strip_unused_gru_y_outputs(model_proto):
    """将未被任何下游消费的 ONNX GRU output[0] (Y) 置为空串 ""。

    芯片编译器会为命名的未消费 Y 输出额外插入 GRU_y_fractal_Transdata（每块白烧 3,163 cycles）。
    置空后符合 ONNX 可选输出规范，且避免产生死格式转换节点。
    """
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


def export(config, out_dir, checkpoint=None, unfold_gru=False, opt_graph=True):
    torch.set_num_threads(1)
    torch.manual_seed(29)
    model = SharedTFEnhancerV7HybridMap(config)
    if checkpoint:
        ckpt = torch.load(checkpoint,map_location="cpu",weights_only=True)
        if ckpt.get("architecture") != "V7HybridMap":
            raise ValueError("checkpoint必须标记architecture=V7HybridMap，禁止把mask头当mapping头")
        if ckpt["config"] != asdict(config):
            raise ValueError("checkpoint 配置与 YAML 不同，禁止静默加载")
        model.load_state_dict(ckpt["model"],strict=True)
    model.eval()
    folded = fold_bn(model, fold_scale=(opt_graph and not unfold_gru)).eval()
    deployed = FrameExport(folded, unfold_gru=unfold_gru, use_freq_gemm=(opt_graph and not unfold_gru)).eval()
    folder = Path(out_dir); folder.mkdir(parents=True,exist_ok=True)
    path = folder / "stage2_v7_hybridmap_frame.onnx"
    # 单一状态张量：图共 2 入 2 出，每帧 4 次 DMA。
    x = torch.randn(1,2*config.num_mics,256,1)
    torch.onnx.export(deployed, (x,model.initial_state()), str(path),
        input_names=["spec_frame","state"],output_names=["enh_frame","state_next"],
        opset_version=17,dynamo=False,do_constant_folding=True)
    graph = onnx.load(path)
    stripped_y = 0
    if not unfold_gru:
        stripped_y = strip_unused_gru_y_outputs(graph)
        if stripped_y:
            onnx.save(graph, str(path))
    onnx.checker.check_model(graph)
    # 真实平台约束：不要动态控制流；芯片后端支持原生 nn.GRU（seq_len=1, batch>1 并行），
    # 拆开 GRU 反而破坏片上融合、增加时延，故默认 unfold_gru=False 保留原生 GRU 算子。
    forbidden = {"Loop","Scan","SequenceConstruct","SequenceAt"}
    found = sorted({n.op_type for n in graph.graph.node} & forbidden)
    if found:
        raise AssertionError(f"静态图出现不应有的动态控制流算子: {found}")
    inferred = onnx.shape_inference.infer_shapes(graph,strict_mode=True).graph
    dims = {v.name:[d.dim_value for d in v.type.tensor_type.shape.dim]
            for v in [*inferred.input,*inferred.value_info,*inferred.output]}
    gru_count = 0
    for node in inferred.node:
        if node.op_type in ("GRU","LSTM","RNN"):
            gru_count += 1
            shape = dims.get(node.input[0])
            if not shape or shape[0] != 1:
                raise AssertionError(
                    f"{node.op_type} 节点 {node.name} 的 seq_len={shape[0] if shape else '未知'}，"
                    "单帧部署图只允许 seq_len=1")
    if not unfold_gru and gru_count != len(config.pattern):
        raise AssertionError(f"默认原生 GRU 模式应有 {len(config.pattern)} 个 GRU 节点，实得 {gru_count}")
    sess = ort.InferenceSession(str(path),providers=["CPUExecutionProvider"])
    # 非零初始状态 + 连续 31 帧，避免只测首帧漏检状态反馈。
    sample = torch.randn(1,config.num_mics,2,256,31)
    initial = torch.randn_like(model.initial_state())*0.1
    with torch.no_grad():
        reference, final_state = model(sample,initial)
    state = initial.numpy()
    outputs = []
    for i in range(sample.shape[-1]):
        frame = sample[...,i:i+1].reshape(1,2*config.num_mics,256,1).numpy()
        y,state = sess.run(None,{"spec_frame":frame,"state":state})
        outputs.append(y)
    actual = np.concatenate(outputs,axis=-1)
    np.testing.assert_allclose(actual,reference.numpy(),atol=1e-5,rtol=1e-4)
    np.testing.assert_allclose(state,final_state.numpy(),atol=1e-5,rtol=1e-4)
    report={"权重来源":"训练 checkpoint" if checkpoint else "随机初始化，仅验证结构与数值",
        "架构":"V7HybridMap",
        "GRU导出模式":"手展开(unfold)" if unfold_gru else "原生GRU(seq_len=1,不拆开)",
        "图精简":"关闭" if (not opt_graph or unfold_gru) else f"opt1/2/3(ERB零转置+折scale+freq_Gemm)+置空{stripped_y}个未用GRU_Y",
        "配置":asdict(config),"ONNX节点数":len(graph.graph.node),
        "输入":{v.name:v.shape for v in sess.get_inputs()},
        "输出最大绝对误差":float(np.max(np.abs(actual-reference.numpy()))),
        "验证":"31 帧连续状态反馈对比原生 GRU 整段前向通过；没有动态 shape"}
    (folder/"导出验证.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))
    from .resource_audit import audit
    budget = audit(path, config)
    budget.update({"可训练参数量": sum(p.numel() for p in model.parameters()),
                   "BN折叠后参数量": sum(p.numel() for p in deployed.model.parameters()),
                   "指令预留来源": "沿用V6旧图预留，新图指令与task待供应商重算"})
    (folder / "资源预算.json").write_text(json.dumps(budget, ensure_ascii=False, indent=2), encoding="utf-8")
    if not budget["规划内存预算通过"]:
        raise RuntimeError("规划内存超预算，请检查资源报告")
    return path


if __name__=="__main__":
    p=argparse.ArgumentParser(description="导出 V7HybridMap 固定单帧图（默认原生 GRU + 置空死Y + opt1/2/3）")
    p.add_argument("--config")
    p.add_argument("--checkpoint")
    p.add_argument("--out",default="shared_tf_enhancer_v7_hybridmap/artifacts")
    p.add_argument("--unfold-gru",action="store_true",help="回退旧版手展开 GRU 门（默认 False，保留原生 GRU）")
    p.add_argument("--no-opt",action="store_true",help="关闭 opt2 残差缩放折叠与 opt3 freq Gemm 改写")
    a=p.parse_args()
    export(load_config(a.config),a.out,a.checkpoint,unfold_gru=a.unfold_gru,opt_graph=not a.no_opt)
