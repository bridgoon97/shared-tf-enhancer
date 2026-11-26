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
        for bands in (16,24):
            c=replace(Config(),high_bands=bands,num_freqs=128+bands)
            folder=Path(__file__).with_name("artifacts")
            if bands!=Config().high_bands:folder=folder/f"b{bands}"
            path=folder/"stage2_v5_mask_frame.onnx"
            self.assertTrue(path.exists(),"请先运行 compare_bands，禁止跳过资源检查")
            r=audit(path,c)
            operators={n.op_type for n in onnx.load(path).graph.node}
            self.assertFalse(operators & {"Sqrt","Sin","Cos","Atan","Loop","Scan","GRU","LSTM"})
            # 空间轴使用实际F；频率Mixer的通道轴则须补齐到16。
            f=c.num_freqs;aligned_f=((f+15)//16)*16
            outer=2*f*(16*32*3+32*16*3)
            per_block=2*(2*32*aligned_f*16+2*f*32*32+2*f*32*96+f*32*32)
            self.assertEqual(r["FLOPs每帧分项"]["卷积_16对齐"],outer+2*per_block)
            self.assertTrue(r["计算预算通过"])
            self.assertTrue(r["规划内存预算通过"])


if __name__=="__main__":unittest.main()
