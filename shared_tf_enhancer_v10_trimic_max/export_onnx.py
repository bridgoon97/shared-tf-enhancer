"""导出 V10TriMicMax 固定单帧 ONNX（默认原生 GRU + 置空死 Y + opt1/2/3），并输出资源审计与 64 MHz 芯片定律预测。"""

from collections import Counter
from dataclasses import asdict
import argparse
import inspect
import json
import math
from pathlib import Path
import numpy as np
import onnx
from onnx import numpy_helper
import onnxruntime as ort
import torch
from .model import load_config, SharedTFEnhancerV10TriMicMax, FrameExport, fold_bn
from .resource_audit import audit


def strip_unused_gru_y_outputs(model_proto):
    """将未被下游消费的 ONNX GRU output[0] (Y) 置为空串 ""，消除死节点 GRU_y_fractal_Transdata。"""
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


def predict_64mhz_cycles(path: Path) -> dict:
    """按 芯片64MHz时延计算定律_完整版 逐 ONNX 节点预测 64 MHz 耗时（含自动插入的 TD/Quant 与原生 GRU）。"""
    bw = 700.0 / 64.0
    al16 = lambda x: ((x + 15) // 16) * 16
    al8 = lambda x: ((x + 7) // 8) * 8
    mte = lambda nb: math.ceil(nb / bw)
    ntot = lambda m, c=0, v=0, gru=False: math.ceil((max(m, c + v) if gru else max(m, c, v)) / 0.7) + 220

    g = onnx.shape_inference.infer_shapes(onnx.load(str(path)), strict_mode=True, data_prop=True).graph
    shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in [*g.input, *g.value_info, *g.output]}
    consts = {v.name: numpy_helper.to_array(v) for v in g.initializer}
    for n in g.node:
        if n.op_type == "Constant":
            attr = {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute}
            consts[n.output[0]] = numpy_helper.to_array(attr["value"])
    for k, arr in consts.items():
        shapes[k] = list(arr.shape)

    prod = {o: n.op_type for n in g.node for o in n.output if o}

    def elems(name: str) -> int:
        return math.prod(shapes[name])

    def trace_prod(tname: str) -> str:
        cur = tname
        for _ in range(4):
            op = prod.get(cur, "INPUT")
            if op in ("Reshape", "Relu"):
                for nn_ in g.node:
                    if cur in nn_.output:
                        cur = nn_.input[0]
                        break
                else:
                    return op
            else:
                return op
        return prod.get(cur, "INPUT")

    def trace_cons(tname: str) -> list[str]:
        res, queue, seen = [], [tname], set()
        while queue:
            cur = queue.pop(0)
            if cur in seen:
                continue
            seen.add(cur)
            for nn_ in g.node:
                if cur in nn_.input:
                    if nn_.op_type in ("Reshape", "Relu"):
                        queue.extend(o for o in nn_.output if o)
                    else:
                        res.append(nn_.op_type)
        return res

    by_cat: Counter[str] = Counter()
    for n in g.node:
        op = n.op_type
        if op in ("Constant", "Reshape", "Relu", "Identity"):
            continue
        if op == "Conv":
            x_name, w_name = n.input[0], n.input[1]
            ws, ys = shapes[w_name], shapes[n.output[0]]
            h, w_dim, cin, cout, kh, kw = ys[2], ys[3], ws[1], ws[0], ws[2], ws[3]
            cube = (h * w_dim * kh * kw * al16(cin) * al8(cout)) // 128
            c_ops = trace_cons(n.output[0])
            stay_cube = bool(c_ops) and all(co in ("Conv", "Gemm") for co in c_ops)
            from_cube = trace_prod(x_name) in ("Conv", "Gemm")
            b_in = elems(x_name) * 1
            b_wt = elems(w_name) * 1 + 12 * cout
            b_out = elems(n.output[0]) * (1 if stay_cube else 2)
            by_cat["Conv"] += ntot(mte(b_in + b_wt + b_out), cube, 0)
            if not from_cube:
                ne = elems(x_name)
                by_cat["Transdata"] += ntot(mte(4 * ne))
                by_cat["AscendQuant"] += ntot(mte(3 * ne), 0, math.ceil(ne / 8))
            if not stay_cube:
                by_cat["Transdata"] += ntot(mte(4 * elems(n.output[0])))
        elif op == "Gemm":
            attrs = {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute}
            x_name, w_name = n.input[0], n.input[1]
            xs, ws = shapes[x_name], shapes[w_name]
            m, k = (xs[1], xs[0]) if attrs.get("transA", 0) else (xs[0], xs[1])
            n_dim = ws[0] if attrs.get("transB", 0) else ws[1]
            cube = (m * al16(k) * al16(n_dim)) // 128
            c_ops = trace_cons(n.output[0])
            stay_cube = bool(c_ops) and all(co in ("Conv", "Gemm") for co in c_ops)
            from_cube = trace_prod(x_name) in ("Conv", "Gemm")
            b_out = m * n_dim * (1 if stay_cube else 2)
            by_cat["Gemm"] += ntot(mte(m * k + k * n_dim + 12 * n_dim + b_out), cube, 0)
            if not from_cube:
                ne = m * k
                by_cat["Transdata"] += ntot(mte(4 * ne))
                by_cat["AscendQuant"] += ntot(mte(3 * ne), 0, math.ceil(ne / 2.909))
            if not stay_cube:
                by_cat["Transdata"] += ntot(mte(4 * m * n_dim))
        elif op == "MatMul":
            x_name, w_name = n.input[0], n.input[1]
            xs, ws = shapes[x_name], shapes[w_name]
            m, k, n_dim = xs[-2], xs[-1], ws[-1]
            cube = (m * al16(k) * al16(n_dim)) // 128
            by_cat["MatMul"] += ntot(mte(m * k + k * n_dim + m * n_dim * 2), cube, 0)
            by_cat["Transdata"] += ntot(mte(4 * m * k)) + ntot(mte(4 * m * n_dim))
            by_cat["AscendQuant"] += ntot(mte(3 * m * k), 0, math.ceil(m * k / 2.909))
        elif op == "GRU":
            xs, rs = shapes[n.input[0]], shapes[n.input[2]]
            _, f_dim, c_dim = xs
            _, _, h_dim = rs
            cube = (f_dim * (al16(c_dim) + al16(h_dim)) * al16(3 * h_dim)) // 128
            vec = math.ceil(0.828125 * f_dim * h_dim)
            has_y = bool(n.output[0])
            wt_b = (c_dim + h_dim) * 3 * h_dim * 2 + 6 * h_dim * 4
            io_b = f_dim * (c_dim + h_dim * (3 if has_y else 2)) * 2
            by_cat["GRU"] += ntot(mte(wt_b + io_b), cube, vec, gru=True)
            by_cat["Transdata"] += ntot(mte(4 * f_dim * c_dim)) + ntot(mte(4 * f_dim * h_dim)) * (3 if has_y else 2)
        elif op in ("Add", "Mul", "Sub"):
            n_in = sum(elems(i) for i in n.input if i and i not in consts)
            n_out = elems(n.output[0])
            by_cat[op] += ntot(mte(2 * (n_in + n_out)), 0, math.ceil(n_out / 16))
        elif op in ("Transpose", "Split", "Concat", "Slice"):
            n_out = sum(elems(o) for o in n.output if o)
            by_cat[op] += ntot(mte(4 * n_out))
        else:
            raise ValueError(f"64MHz 预测器未覆盖算子: {op}")

    tot = sum(by_cat.values())
    return {
        "口径": "基于 芯片64MHz时延计算定律_完整版（64MHz, 128 MAC/cyc, 700 MB/s, 原生GRU串联）",
        "预测总cycles": tot,
        "预测耗时_ms": round(tot / 64000.0 + 0.200, 2),
        "分算子预测cycles": dict(by_cat),
    }


def export(config, out_dir, checkpoint=None, opt_graph=True, filename="stage2_v10_trimic_max_frame.onnx"):
    torch.set_num_threads(1)
    torch.manual_seed(29)
    model = SharedTFEnhancerV10TriMicMax(config)
    if checkpoint:
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if ckpt.get("architecture") != "V10TriMicMax":
            raise ValueError("checkpoint 必须标记 architecture=V10TriMicMax")
        if ckpt["config"] != asdict(config):
            raise ValueError("checkpoint 配置与 YAML 不同，禁止静默加载")
        model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    folded = fold_bn(model, fold_scale=opt_graph).eval()
    deployed = FrameExport(folded, use_freq_gemm=opt_graph).eval()
    folder = Path(out_dir)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / filename
    x = torch.randn(1, 2 * config.num_mics, 256, 1)
    export_kwargs = dict(
        input_names=["spec_frame", "state"],
        output_names=["enh_frame", "state_next"],
        opset_version=17,
        do_constant_folding=True,
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False
    torch.onnx.export(deployed, (x, model.initial_state()), str(path), **export_kwargs)
    graph = onnx.load(path)
    stripped_y = strip_unused_gru_y_outputs(graph)
    if stripped_y:
        onnx.save(graph, str(path))
    onnx.checker.check_model(graph)

    forbidden = {"Loop", "Scan", "SequenceConstruct", "SequenceAt", "BatchNormalization", "LayerNormalization"}
    found = sorted({n.op_type for n in graph.graph.node} & forbidden)
    if found:
        raise AssertionError(f"静态图出现禁止算子: {found}")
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
                raise AssertionError(f"{node.op_type} 节点 seq_len={shape[0] if shape else '未知'}，只允许 seq_len=1")
    if gru_count != len(config.pattern):
        raise AssertionError(f"应有 {len(config.pattern)} 个原生 GRU 节点，实得 {gru_count}")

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
        "架构": "V10TriMicMax",
        "GRU导出模式": "原生GRU(seq_len=1,不拆开)",
        "图精简": f"opt1/2/3+置空{stripped_y}个未用GRU_Y" if opt_graph else f"关闭opt2/3+置空{stripped_y}个未用GRU_Y",
        "配置": asdict(config),
        "状态分段通道": model.state_layout(),
        "ONNX节点数": len(graph.graph.node),
        "输入": {v.name: v.shape for v in sess.get_inputs()},
        "输出最大绝对误差": float(np.max(np.abs(actual - reference.numpy()))),
        "状态最大绝对误差": float(np.max(np.abs(state - final_state.numpy()))),
        "验证": "31 帧连续状态反馈（含因果 k_t=3 历史缓存与 GRU 状态）对比整段前向通过；无动态 shape",
    }
    (folder / "导出验证.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))

    budget = audit(path, config)
    budget.update(
        {
            "可训练参数量": sum(p.numel() for p in model.parameters()),
            "BN折叠后参数量": sum(p.numel() for p in deployed.model.parameters()),
            "指令预留来源": "沿用 V6 旧图预留（319,028 B）作保守参考",
            "64MHz定律预测": predict_64mhz_cycles(path),
        }
    )
    (folder / "资源预算.json").write_text(json.dumps(budget, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"规划总内存_MB": round(budget["规划总内存字节"] / 1e6, 3),
                      "内存达标": budget["规划内存预算通过"],
                      "64MHz定律预测": budget["64MHz定律预测"]}, ensure_ascii=False, indent=2))
    if not budget["规划内存预算通过"]:
        raise RuntimeError(f"规划内存超预算: {budget['规划总内存字节']} > {config.max_memory_bytes}")
    return path


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="导出 V10TriMicMax 固定单帧图（原生 GRU + 因果 k_t=3 + opt1/2/3）")
    p.add_argument("--config")
    p.add_argument("--checkpoint")
    p.add_argument("--out", default="shared_tf_enhancer_v10_trimic_max/artifacts")
    p.add_argument("--no-opt", action="store_true", help="关闭 opt2 残差缩放折叠与 opt3 freq Gemm")
    a = p.parse_args()
    export(load_config(a.config), a.out, a.checkpoint, opt_graph=not a.no_opt)
