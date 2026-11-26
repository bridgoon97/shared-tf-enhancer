"""导出单帧静态 ONNX，并用 ORT 对比整段训练路径与连续帧状态传递。"""
from pathlib import Path
from dataclasses import asdict
import argparse
import json
import numpy as np
import torch
import onnx
import onnxruntime as ort
from .model import Config, load_config, SharedTFEnhancerV5Mask, FrameExport, fold_bn


def export(config, out_dir, checkpoint=None):
    torch.set_num_threads(1)
    torch.manual_seed(29)
    model = SharedTFEnhancerV5Mask(config)
    if checkpoint:
        ckpt = torch.load(checkpoint,map_location="cpu",weights_only=True)
        if ckpt["config"] != asdict(config):
            raise ValueError("checkpoint 配置与 YAML 不同，禁止静默加载")
        model.load_state_dict(ckpt["model"],strict=True)
    model.eval()
    deployed = FrameExport(fold_bn(model)).eval()
    folder = Path(out_dir); folder.mkdir(parents=True,exist_ok=True)
    path = folder / "stage2_v5_mask_frame.onnx"
    state_names = [f"h{i}" for i in range(len(config.pattern))]
    x = torch.randn(1,2*config.num_mics,256,1)
    torch.onnx.export(deployed, (x,*model.initial_state()), str(path),
        input_names=["spec_frame",*state_names],output_names=["enh_frame",*[f"{n}_next" for n in state_names]],
        opset_version=17,dynamo=False,do_constant_folding=True)
    graph = onnx.load(path)
    onnx.checker.check_model(graph)
    forbidden = {"Loop","Scan","GRU","LSTM","SequenceConstruct","SequenceAt"}
    found = sorted({n.op_type for n in graph.graph.node} & forbidden)
    if found:
        raise AssertionError(f"静态图出现不应有的控制流/递归算子: {found}")
    sess = ort.InferenceSession(str(path),providers=["CPUExecutionProvider"])
    # 非零初始状态 + 连续 7 帧，避免只测首帧漏检状态反馈。
    sample = torch.randn(1,config.num_mics,2,256,7)
    initial = tuple(torch.randn_like(s)*0.1 for s in model.initial_state())
    with torch.no_grad():
        reference, final_state = model(sample,initial)
    states = [s.numpy() for s in initial]
    outputs = []
    for i in range(sample.shape[-1]):
        frame = sample[...,i:i+1].reshape(1,2*config.num_mics,256,1).numpy()
        y,*states = sess.run(None,{"spec_frame":frame,**dict(zip(state_names,states))})
        outputs.append(y)
    actual = np.concatenate(outputs,axis=-1)
    np.testing.assert_allclose(actual,reference.numpy(),atol=1e-5,rtol=1e-4)
    for a,b in zip(states,final_state):
        np.testing.assert_allclose(a,b.numpy(),atol=1e-5,rtol=1e-4)
    report={"权重来源":"训练 checkpoint" if checkpoint else "随机初始化，仅验证结构与数值",
        "配置":asdict(config),"ONNX节点数":len(graph.graph.node),
        "输入":{v.name:v.shape for v in sess.get_inputs()},
        "输出最大绝对误差":float(np.max(np.abs(actual-reference.numpy()))),
        "验证":"7 帧连续状态反馈对比原生 GRU 整段前向通过；没有动态 shape"}
    (folder/"导出验证.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))
    return path


if __name__=="__main__":
    p=argparse.ArgumentParser(description="导出 V5Mask 固定单帧图")
    p.add_argument("--config")
    p.add_argument("--checkpoint")
    p.add_argument("--out",default="shared_tf_enhancer_v5_mask/artifacts")
    a=p.parse_args()
    export(load_config(a.config),a.out,a.checkpoint)
