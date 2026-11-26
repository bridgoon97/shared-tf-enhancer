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
        path=Path(__file__).with_name("artifacts")/"stage2_v5_frame.onnx"
        self.assertTrue(path.exists(),"请先运行 export_onnx，禁止跳过资源检查")
        r=audit(path,Config())
        # 独立按本版拓扑计算普通卷积的乘加数。
        outer=2*128*(16*32*3+32*16*3)
        per_block=2*(2*32*128*160+2*128*32*32+2*128*32*96+128*32*32)
        self.assertEqual(r["FLOPs每帧分项"]["卷积_16对齐"],outer+2*per_block)
        self.assertIsNone(r["计算预算通过"])
        self.assertTrue(r["规划内存预算通过"])


if __name__=="__main__":unittest.main()
