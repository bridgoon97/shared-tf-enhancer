"""静态 ONNX 算术/活跃张量预算，不替代供应商编译器或实际 SRAM 分配报告。"""
import argparse
from collections import Counter
from pathlib import Path
import math
import json
import numpy as np
import onnx
from onnx import numpy_helper
from .model import load_config


def align(x,a): return ((x+a-1)//a)*a
def elements(shape): return math.prod(shape)


def audit(path,c):
    graph=onnx.shape_inference.infer_shapes(onnx.load(path),strict_mode=True,data_prop=True).graph
    shapes={v.name:[d.dim_value for d in v.type.tensor_type.shape.dim]
            for v in [*graph.input,*graph.value_info,*graph.output]}
    constants={v.name:numpy_helper.to_array(v) for v in graph.initializer}
    for n in graph.node:
        if n.op_type=="Constant":
            attr={a.name:onnx.helper.get_attribute_value(a) for a in n.attribute}
            constants[n.output[0]]=numpy_helper.to_array(attr["value"])
        elif n.op_type=="Identity" and n.input[0] in constants:
            constants[n.output[0]]=constants[n.input[0]]
    for name,arr in constants.items(): shapes[name]=list(arr.shape)
    used={x for n in graph.node for x in [*n.input,*n.output] if x}
    missing=used-set(shapes)
    if missing: raise ValueError(f"未解析 shape: {sorted(missing)}")
    for name in used-constants.keys():
        if any(v<=0 for v in shapes[name]): raise ValueError(f"非静态 shape: {name}")

    gru_y_outputs={n.output[0] for n in graph.node if n.op_type=="GRU" and n.output and n.output[0]}

    def storage(name):
        shape=list(shapes[name])
        if name in gru_y_outputs: shape[-1]=align(shape[-1],16)
        elif len(shape)==4: shape[1]=align(shape[1],16)
        elif len(shape)==3: shape[-1]=align(shape[-1],16)
        elif len(shape)==2: shape=[align(v,16) for v in shape]
        # 浮点数据流按 FP16，两字节；不因 INT8 潜力缩小本次预算。
        return align(max(1,elements(shape))*2,512)

    # 卷积/矩阵乘/Gemm/GRU 的滤波器按部署 dtype 计；bias 与整型常量单列。
    # GRU 输入顺序：0=X, 1=W(filter), 2=R(filter), 3=B(bias, 2D [dir,6H])。
    filters={x for n in graph.node if n.op_type in ("Conv","MatMul","Gemm")
             for x in n.input[1:2] if x in constants}
    filters.update(x for n in graph.node if n.op_type=="GRU"
                   for x in n.input[1:3] if x in constants)
    gru_biases={x for n in graph.node if n.op_type=="GRU"
                for x in n.input[3:4] if x in constants}
    gemm_transb={n.input[1]: bool({a.name:onnx.helper.get_attribute_value(a) for a in n.attribute}.get("transB",0))
                 for n in graph.node if n.op_type=="Gemm" and len(n.input)>1}
    weights={}; dequant=0
    for name,array in constants.items():
        key=id(array)
        if key in weights: continue
        # 仅复用同一 initializer/Identity 别名；不同名称即使当前数值相同
        # 也分别计数，避免随机模型的零 bias 被去重后低估训练后内存。
        if array.dtype.kind!="f":
            per=array.dtype.itemsize
        elif name in gru_biases:
            per=c.bias_bytes_per_element
        elif name in filters or array.ndim>1:
            per=c.weight_bytes_per_element
        else:
            per=c.bias_bytes_per_element
        weights[key]=align(array.size*per+32,512)
    if c.dequant_bytes_per_output_channel:
        # INT8 的逐通道反量化表：按【打包成一块】计，不做逐张量 512B 对齐
        # （用户工具口径：2,432 个输出通道 × 8 B = 19,456 B，无逐表对齐）。
        def _out_ch(name):
            s=shapes[name]
            if len(s)==3: return s[0]*s[1]   # GRU W/R: [num_dir, 3H, in_dim]
            if len(s)==4: return s[0]        # Conv: [Cout, Cin, kh, kw]
            if name in gemm_transb and gemm_transb[name]: return s[0]  # Gemm transB=1: [N, K]
            return s[-1]                     # MatMul / Gemm transB=0: [K, N]
        channels=sum(_out_ch(name) for name in filters)
        dequant=align(channels*c.dequant_bytes_per_output_channel,512)
    flops=Counter(); copies=0
    for n in graph.node:
        outs=[o for o in n.output if o]
        if not outs or all(o in constants for o in outs): continue
        shape=shapes[outs[0]]; count=max(1,elements(shape))
        if n.op_type=="Conv":
            weight=shapes[n.input[1]]
            attrs={a.name:onnx.helper.get_attribute_value(a) for a in n.attribute}
            if attrs.get("group",1)!=1: raise ValueError("预算器仅支持普通卷积")
            batch,co,h,w=shape
            flops["卷积_16对齐"]+=2*batch*h*w*align(co,16)*align(weight[1],16)*math.prod(weight[2:])
        elif n.op_type=="MatMul":
            # 供应商口径（2026-10-29 确认）：矩阵乘只有 K 与 N 需要 16 对齐，
            # M 不需要。此前本规则把 M 也一并对齐，会把逐频点投影（M=1）
            # 的计费虚高 16 倍，并据此得出过错误的形式选择结论。
            a,b=shapes[n.input[0]],shapes[n.input[1]]
            batch=elements(np.broadcast_shapes(tuple(a[:-2]),tuple(b[:-2])))
            flops["矩阵乘_KN16对齐_M不对齐"]+=2*batch*a[-2]*align(a[-1],16)*align(b[-1],16)
        elif n.op_type=="Gemm":
            attrs={a.name:onnx.helper.get_attribute_value(a) for a in n.attribute}
            a,b=shapes[n.input[0]],shapes[n.input[1]]
            m,k=(a[1],a[0]) if attrs.get("transA",0) else (a[0],a[1])
            n_dim=b[0] if attrs.get("transB",0) else b[1]
            flops["Gemm_KN16对齐_M不对齐"]+=2*m*align(k,16)*align(n_dim,16)
        elif n.op_type=="GRU":
            # ONNX GRU: X=[seq,batch,I], W=[dir,3H,I], R=[dir,3H,H]
            x_s,w_s,r_s=shapes[n.input[0]],shapes[n.input[1]],shapes[n.input[2]]
            seq,batch,in_dim=x_s; num_dir,h3,h_dim=r_s
            flops["GRU矩阵投影_16对齐"]+=2*seq*batch*num_dir*align(h3,16)*(align(in_dim,16)+align(h_dim,16))
            flops["GRU门控非线性估计_每元素20操作"]+=3*20*seq*batch*num_dir*h_dim
            flops["GRU门控逐元素估计"]+=8*seq*batch*num_dir*h_dim
        elif n.op_type=="LayerNormalization": flops["归一化估计"]+=10*count
        elif n.op_type in ("Sigmoid","Tanh"):
            flops["非线性估计_每元素20操作"]+=20*count
        elif n.op_type=="Reciprocal":
            flops["倒数估计_每元素20操作"]+=20*count
        elif n.op_type in ("Add","Sub","Mul","Div","Relu","Sqrt","ReduceMean","ReduceSum"):
            flops["逐元素与归约估计"]+=max(count,max(elements(shapes[i]) for i in n.input if i))
        elif n.op_type in ("Transpose","Reshape","Concat","Slice","Split","Identity"):
            copies+=sum(storage(o) for o in n.output)
        else: raise ValueError(f"未覆盖的非计算算子，需补预算规则: {n.op_type}")

    # 静态拓扑存活分析：不假设 inplace；每个中间张量按独立存储。
    inputs=[v.name for v in graph.input if v.name not in constants]
    outputs=[v.name for v in graph.output]
    uses=Counter(i for n in graph.node for i in n.input if i and i not in constants)
    uses.update(outputs)
    live={i:storage(i) for i in inputs}; peak=sum(live.values()); peak_node="输入"
    for n in graph.node:
        for o in n.output:
            if o and o not in constants: live[o]=storage(o)
        size=sum(live.values())
        if size>peak: peak,peak_node=size,n.name
        for i in n.input:
            if i in uses:
                uses[i]-=1
                if uses[i]==0: live.pop(i,None)
        for o in n.output:
            if o and uses[o]==0: live.pop(o,None)
    weights_total=sum(weights.values())+dequant
    # 输入/状态由调用方持有：即使图中已消费仍保留；输出也预留独立目标缓冲。
    # 和活跃张量有重复计算，作为不依赖原地重用的保守余量。
    # 状态持久缓冲的归属由 state_storage 决定；工作副本始终已在 peak 里。
    state_names={v for v in inputs+outputs if v.startswith("state") or v.startswith("h")}
    state_bytes=sum(storage(v) for v in inputs+outputs if v in state_names)
    counted=c.state_storage=="npu_reserved"
    external=sum(storage(v) for v in inputs+outputs if counted or v not in state_names)
    # 只有常驻片上这一档，才需要状态与活跃张量同时在片上存活。
    on_chip_peak=peak+(state_bytes if c.state_storage=="on_chip_resident" else 0)
    total=weights_total+peak+external+c.instruction_task_reserve_bytes+c.other_runtime_reserve_bytes
    fps=c.sample_rate/c.hop_length
    report={"口径":"固定 B=1/T=1；FP16张量；通道16对齐；512B分配；MAC=2FLOPs；非芯片编译结果",
      "FLOPs每帧分项":dict(flops),"FLOPs每帧":sum(flops.values()),
      "FLOPs每秒音频":int(sum(flops.values())*fps),"重排等输出字节每帧_非实测带宽":copies,
      "按initializer共享的常量对齐字节":weights_total,"图活跃张量峰值字节_含部分IO状态":peak,
      "额外预留IO状态双缓冲字节":external,"峰值节点":peak_node,
      "权重口径":f"滤波器 {c.weight_bytes_per_element}B/元素, bias {c.bias_bytes_per_element}B/元素"
                 + (f", dequant {c.dequant_bytes_per_output_channel}B/输出通道" if c.dequant_bytes_per_output_channel else ""),
      "INT8反量化表字节":dequant,
      "状态存储归属":c.state_storage,"状态持久缓冲字节":state_bytes,
      "状态是否计入NPU预算":counted,
      "需验证的片上共存峰值字节":on_chip_peak,
      "指令与task预留字节_未实测":c.instruction_task_reserve_bytes,
      "其他运行时预留字节_未实测":c.other_runtime_reserve_bytes,
      "规划总内存字节":total,"内存剩余额度字节":c.max_memory_bytes-total,
      "计算预算通过":sum(flops.values())*fps<c.max_flops_per_second,
      "规划内存预算通过":total<c.max_memory_bytes,
      "芯片验收":"待供应商编译器复核；指令、workspace、布局搬运不可由此证明",
      "算子计数":dict(Counter(n.op_type for n in graph.node))}
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description="V7MagERB 单帧预算检查")
    p.add_argument("--onnx",default="shared_tf_enhancer_v7_magerb/artifacts/stage2_v7_magerb_mag_mask_frame.onnx")
    p.add_argument("--config")
    a=p.parse_args(); r=audit(a.onnx,load_config(a.config))
    Path(a.onnx).with_name("资源预算.json").write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(r,ensure_ascii=False,indent=2))
    if not r["计算预算通过"] or not r["规划内存预算通过"]: raise SystemExit(1)
