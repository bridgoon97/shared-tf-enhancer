"""用独立小图校验预算器，再检查交付静态图；不替代芯片编译报告。"""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
import numpy as np
import onnx
from onnx import helper as h, TensorProto as T, numpy_helper
from .model import Config
from .resource_audit import audit


class BudgetTests(unittest.TestCase):
    def test_reciprocal_budget_rule(self):
        with tempfile.TemporaryDirectory() as folder:
            graph=h.make_graph([h.make_node("Reciprocal",["x"],["y"])],"倒数预算校验",
                [h.make_tensor_value_info("x",T.FLOAT,[1,16,4,1])],
                [h.make_tensor_value_info("y",T.FLOAT,[1,16,4,1])])
            model=h.make_model(graph,opset_imports=[h.make_opsetid("",17)])
            path=Path(folder)/"reciprocal.onnx";onnx.save(model,path)
            r=audit(path,Config())
            self.assertEqual(r["FLOPs每帧分项"]["倒数估计_每元素20操作"],16*4*20)

    def test_matmul_aligns_kn_but_not_m(self):
        """供应商口径：矩阵乘只有 K 与 N 需 16 对齐，M 不需要。

        早前本规则把 M 也对齐，使逐频点投影（M=1）计费虚高 16 倍，
        并据此得出过错误的「conv 比 matmul 省 16 倍」结论。此处锁死口径。
        """
        with tempfile.TemporaryDirectory() as folder:
            # M=1（逐频点）与 M=152（频点折进 M 轴）必须给出相同计费，
            # 且都等于 2·152·align(32,16)·align(96,16)。
            for shape_a,shape_b,out in (([1,152,1,32],[32,96],[1,152,1,96]),
                                        ([152,32],[32,96],[152,96])):
                graph=h.make_graph([h.make_node("MatMul",["x","w"],["y"])],"矩阵乘校验",
                    [h.make_tensor_value_info("x",T.FLOAT,shape_a)],
                    [h.make_tensor_value_info("y",T.FLOAT,out)],
                    [numpy_helper.from_array(np.ones(shape_b,dtype=np.float32),"w")])
                model=h.make_model(graph,opset_imports=[h.make_opsetid("",17)])
                path=Path(folder)/"matmul.onnx";onnx.save(model,path)
                r=audit(path,Config())
                self.assertEqual(r["FLOPs每帧分项"]["矩阵乘_KN16对齐_M不对齐"],2*152*32*96)
            # K=24 必须被对齐到 32，否则口径又退回未对齐。
            graph=h.make_graph([h.make_node("MatMul",["x","w"],["y"])],"K对齐校验",
                [h.make_tensor_value_info("x",T.FLOAT,[4,24])],
                [h.make_tensor_value_info("y",T.FLOAT,[4,128])],
                [numpy_helper.from_array(np.ones((24,128),dtype=np.float32),"w")])
            model=h.make_model(graph,opset_imports=[h.make_opsetid("",17)])
            path=Path(folder)/"k.onnx";onnx.save(model,path)
            self.assertEqual(audit(path,Config())["FLOPs每帧分项"]["矩阵乘_KN16对齐_M不对齐"],
                             2*4*32*128)

    def test_conv_arithmetic_and_budget_rejection(self):
        with tempfile.TemporaryDirectory() as folder:
            for cout in (16,32):
                graph=h.make_graph([h.make_node("Conv",["x","w"],["y"])],"校验",
                    [h.make_tensor_value_info("x",T.FLOAT,[1,16,4,1])],
                    [h.make_tensor_value_info("y",T.FLOAT,[1,cout,4,1])],
                    [numpy_helper.from_array(np.ones((cout,16,1,1),dtype=np.float32),"w")])
                model=h.make_model(graph,opset_imports=[h.make_opsetid("",17)])
                path=Path(folder)/"test.onnx";onnx.save(model,path)
                r=audit(path,Config())
                self.assertEqual(r["FLOPs每帧"],2*4*16*cout)
                rejected=audit(path,replace(Config(),max_flops_per_second=1,max_memory_bytes=1))
                self.assertFalse(rejected["计算预算通过"])
                self.assertFalse(rejected["规划内存预算通过"])

    def test_delivered_static_graph(self):
        for bands in (16,32):
            c=replace(Config(),high_bands=bands,num_freqs=128+bands)
            folder=Path(__file__).with_name("artifacts")
            if bands!=Config().high_bands:folder=folder/f"b{bands}"
            path=folder/"stage2_v6_linmask_frame.onnx"
            self.assertTrue(path.exists(),"请先运行 compare_bands，禁止跳过资源检查")
            r=audit(path,c)
            nodes=onnx.load(path).graph.node
            operators={n.op_type for n in nodes}
            # Sqrt/Sin/Cos/Atan 属旧有界掩码参数化的痕迹；Loop/Scan 是动态控制流。
            # GRU/LSTM 并不在禁用之列：平台支持它们，只要求单帧内 seq_len=1，
            # 该规则由 export_onnx.py 统一检查。本设计选择把门投影写成逐频点
            # 1×1 卷积（规格推荐的形式），所以图里本就不会出现 GRU 节点。
            self.assertFalse(operators & {"Sqrt","Sin","Cos","Atan","Loop","Scan"})
            # 掩码路径必须是纯线性：图里的 Sigmoid/Tanh 只能来自 GRU 门，
            # 每个块 2 个 Sigmoid（r、z）+ 1 个 Tanh（候选）。多出来即说明
            # 有人把有界化加回了掩码头，会重新引入深压区的梯度衰减。
            depth=len(c.pattern)
            self.assertEqual(sum(n.op_type=="Sigmoid" for n in nodes),2*depth)
            self.assertEqual(sum(n.op_type=="Tanh" for n in nodes),depth)
            # 图中不得出现 Clip：掩码无界是本版的核心不变量，
            # 任何 clamp 都会让部署图不再等于被训练的那个函数。
            self.assertEqual(sum(n.op_type=="Clip" for n in nodes),0)
            # 平台规格「警惕不能融合的归一化」：交付图里不得残留任何归一化算子。
            # freq/channel 的 BN 向前折进卷积，time_norm 的 BN 向后吸收进
            # GRU 输入投影；LayerNorm 一旦被加回来就无法折叠，会在此失败。
            self.assertFalse(operators & {"LayerNormalization","BatchNormalization",
                                          "InstanceNormalization","GroupNormalization"})
            self.assertNotIn("归一化估计",r["FLOPs每帧分项"])
            # 空间轴使用实际 F；通道轴须补齐到 16。全部从 config 推导，
            # 不写死 dim/freq_rank/hidden，否则换容量档时这条断言会假失败。
            A=lambda v:((v+15)//16)*16
            f,dim,hid=c.num_freqs,c.dim,c.hidden_dim
            rank,ch=c.freq_rank,c.channel_hidden
            # encoder(2M->dim,k=3) + low_head(dim->2,在128点) + high_head(dim->1,在bands点)
            outer=2*f*A(dim)*A(2*c.num_mics)*3 + 2*f*16*A(dim)*3
            per=(4*dim*A(rank)*A(f)        # freq 支路两个 1x1，空间轴是 dim
                 +4*f*A(ch)*A(dim)         # channel 支路两个 1x1
                 +2*f*A(3*hid)*A(dim)      # GRU 输入投影 gx
                 +2*f*A(3*hid)*A(hid)      # GRU 状态投影 gh
                 +2*f*A(dim)*A(hid))       # 时间支路 proj
            self.assertEqual(r["FLOPs每帧分项"]["卷积_16对齐"],
                             outer+len(c.pattern)*per)
            self.assertTrue(r["计算预算通过"])
            self.assertTrue(r["规划内存预算通过"])


if __name__=="__main__":unittest.main()
