"""线性掩码的表达力、无界性、梯度均匀性与高频抑制可达性；不依赖训练结果。

容差约定：ERB 矩阵按部署需要以 float32 存储（erb.py 里 .float()），
即使模型 .double()，经 synthesis 重建的高频路径仍带 float32 舍入
（实测 synthesis 行和与 1 的偏差为 2.98e-8 = float32 eps）。
因此高频断言用 float32 量级容差，而 0-4 kHz 直通路径必须精确。
"""
from dataclasses import replace
from pathlib import Path
import json
import math
import unittest
import numpy as np
import torch
from .model import Config, SharedTFEnhancerV6LinMask

ERB_ATOL, ERB_RTOL = 1e-7, 1e-6


class MaskTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        self.m=SharedTFEnhancerV6LinMask().double().eval()

    def flat_gain(self, model, gain):
        """把两个头压成常量增益，便于与解析值逐点比较。"""
        with torch.no_grad():
            model.low_head.weight.zero_();model.high_head.weight.zero_()
            model.low_head.bias[0]=gain;model.low_head.bias[1]=0.0
            model.high_head.bias.fill_(gain)

    def assert_flat(self, y, ref, gain):
        """低频直通路径要求精确；高频经 ERB 重建按 float32 容差。"""
        torch.testing.assert_close(y[:,:,:128],gain*ref[:,:,:128],atol=0,rtol=0)
        torch.testing.assert_close(y[:,:,128:],gain*ref[:,:,128:],atol=ERB_ATOL,rtol=ERB_RTOL)

    def test_erb_geometry(self):
        erb=self.m.erb
        c=self.m.config
        self.assertEqual(erb.analysis_matrix.shape,(c.high_bands,128))
        self.assertEqual(erb.synthesis_matrix.shape,(128,c.high_bands))
        self.assertTrue((erb.synthesis_matrix>=0).all())
        # 行和为 1：带内增益是凸组合，常增益展开后逐 bin 复现（到 float32 精度）。
        torch.testing.assert_close(erb.synthesis_matrix.sum(1),torch.ones(128,dtype=torch.double),
                                   atol=ERB_ATOL,rtol=ERB_RTOL)
        x=torch.randn(2,2,2,256,3,dtype=torch.double)
        z=erb.encode(x)
        self.assertEqual(z.shape,(2,2,2,c.num_freqs,3))
        # 0-4000 Hz 直通：前 128 个 bin 逐点原样，无任何压缩。
        torch.testing.assert_close(z[...,:128,:],x[...,:128,:],atol=0,rtol=0)

    def test_mask_is_head_output_verbatim(self):
        """直接输出：掩码【逐位】等于两个头的输出，没有 sigmoid / 有界化。"""
        c=self.m.config
        z=torch.randn(1,c.dim,c.num_freqs,3,dtype=torch.double)
        ref=torch.randn(1,2,256,3,dtype=torch.double)
        _,mask=self.m.mask_output(z,ref)
        head_low=self.m.low_head(z[:,:,:128])
        torch.testing.assert_close(mask[:,0:1,:128],head_low[:,0:1],atol=0,rtol=0)
        torch.testing.assert_close(mask[:,1:2,:128],head_low[:,1:2],atol=0,rtol=0)
        head_high=self.m.expand_high_gain(self.m.high_head(z[:,:,128:]))
        torch.testing.assert_close(mask[:,0:1,128:],head_high,atol=0,rtol=0)

    def test_gradient_constant_at_any_suppression_depth(self):
        """核心性质：dM/d(bias) 恒为 1，与压制深度无关。

        对照 U*sigmoid(a)：压到 M=1e-3 时梯度衰减到直通处的 1/500，
        等于把刚去掉的 mask_floor 以软形式加了回来。
        """
        x=torch.randn(1,2,2,256,4,dtype=torch.double)
        observed=[]
        for target in (1.0,0.178,0.01,0.001,1e-6):
            self.flat_gain(self.m,target)
            self.m.low_head.bias.grad=None;self.m.high_head.bias.grad=None
            _,_,mask=self.m(x,return_mask=True)
            mask[:,0].sum().backward()
            observed.append((self.m.low_head.bias.grad[0].item(),
                             self.m.high_head.bias.grad.sum().item()))
        # 低频 128 bin x 4 帧，每元素 dM/dbias 精确为 1。
        for low_grad,_ in observed:
            self.assertEqual(low_grad,128*4.0)
        # 高频为 S 全元素和 x 帧数，同样与 bias 取值无关（float32 容差）。
        for _,high_grad in observed:
            self.assertAlmostEqual(high_grad,128*4.0,places=4)
        # 任意压制深度下梯度逐位相同：无饱和、无深压区梯度衰减。
        self.assertEqual(len(set(observed)),1,f"梯度随压制深度变化: {observed}")

    def test_no_floor_arbitrarily_deep_suppression(self):
        """没有 mask_floor：可压到任意接近 0，输出等于目标增益。"""
        x=torch.randn(1,2,2,256,6,dtype=torch.double)
        for gain_db in (-15.0,-40.0,-80.0):
            gain=10**(gain_db/20)
            self.flat_gain(self.m,gain)
            y,_=self.m(x)
            self.assert_flat(y,x[:,0],gain)
            ratio=y.square().sum()/x[:,0].square().sum()
            self.assertAlmostEqual(10*math.log10(ratio.item()),gain_db,places=4)

    def test_high_band_shared_gain_exact(self):
        """高频 ERB 带内共享实增益 -> 逐 bin 达成目标衰减（抑制可达性）。"""
        x=torch.randn(1,2,2,256,8,dtype=torch.double)
        for gain_db in (-15.0,-40.0):
            gain=10**(gain_db/20)
            with torch.no_grad():
                self.m.high_head.weight.zero_();self.m.high_head.bias.fill_(gain)
            y,_,mask=self.m(x,return_mask=True)
            torch.testing.assert_close(y[:,:,128:],x[:,0,:,128:]*gain,atol=ERB_ATOL,rtol=ERB_RTOL)
            ratio=y[:,:,128:].square().sum()/x[:,0,:,128:].square().sum()
            self.assertAlmostEqual(10*math.log10(ratio.item()),gain_db,places=4)
            torch.testing.assert_close(mask[:,0,128:],torch.full_like(mask[:,0,128:],gain),
                                       atol=ERB_ATOL,rtol=ERB_RTOL)

    def test_negative_high_gain_allowed(self):
        """高频实增益允许为负：不加 ReLU/abs，避免引入死区。"""
        x=torch.randn(1,2,2,256,3,dtype=torch.double)
        with torch.no_grad():
            self.m.high_head.weight.zero_();self.m.high_head.bias.fill_(-0.4)
        y,_,mask=self.m(x,return_mask=True)
        self.assertLess(mask[:,0,128:].max().item(),0.0)
        torch.testing.assert_close(y[:,:,128:],-0.4*x[:,0,:,128:],atol=ERB_ATOL,rtol=ERB_RTOL)

    def test_multiplicative_identity_and_zero_reference(self):
        x=torch.randn(1,2,2,256,4,dtype=torch.double)
        y,_,mask=self.m(x,return_mask=True)
        complex_mask=torch.complex(mask[:,0],mask[:,1])
        expected=torch.complex(x[:,0,0],x[:,0,1])*complex_mask
        torch.testing.assert_close(torch.complex(y[:,0],y[:,1]),expected)
        # 高频为实增益，虚部恒 0：相位修正在压缩域不可表达。
        torch.testing.assert_close(mask[:,1,128:],torch.zeros_like(mask[:,1,128:]),atol=0,rtol=0)
        # 零参考、非零 VPU 也不能凭空合成语音：这是乘性路径的边界。
        x[:,0].zero_();out,_=self.m(x)
        torch.testing.assert_close(out,torch.zeros_like(out),atol=0,rtol=0)

    def test_initial_operating_point_both_bands(self):
        """初始工作点由 bias 直接给出，偏向压制但不为 0（避开 ell 项梯度死点）。"""
        self.assertEqual(Config().initial_gain,0.3)
        x=torch.randn(1,2,2,256,3,dtype=torch.double)
        for bands in (16,32):
            model=SharedTFEnhancerV6LinMask(
                replace(Config(),high_bands=bands,num_freqs=128+bands)).double().eval()
            with torch.no_grad():
                model.low_head.weight.zero_();model.high_head.weight.zero_()
            y,_=model(x)
            # bias 在 float32 模型里写入后再 .double()，故实际工作点是 float32(0.3)。
            stored=model.low_head.bias[0].item()
            self.assertAlmostEqual(stored,0.3,places=7)
            torch.testing.assert_close(model.high_head.bias,
                                       torch.full_like(model.high_head.bias,stored),atol=0,rtol=0)
            self.assert_flat(y,x[:,0],stored)

    def test_initial_gain_is_not_passthrough(self):
        """2.0*sigmoid(0)=1.0 恰好是直通；线性参数化必须能避开这一点。"""
        self.assertLess(Config().initial_gain,0.5)
        self.assertGreater(Config().initial_gain,0.0)
        with self.assertRaises(ValueError):
            replace(Config(),initial_gain=0.0)
        with self.assertRaises(ValueError):
            replace(Config(),initial_gain=1.5)

    def test_no_bounding_anywhere(self):
        """掩码两个方向都无界：没有 floor、没有上界、没有 clamp 开关。

        任何在图里饱和掩码的做法都会制造训练/部署不一致，并把发散藏起来；
        可观测性由 mask_stats 提供，爆音保护属于下游输出限幅器。
        """
        self.assertNotIn("mask_clip",Config().__dataclass_fields__,
                         "不得重新引入掩码 clamp 配置")
        x=torch.randn(1,2,2,256,3,dtype=torch.double)
        for extreme in (50.0,-50.0,1e-6):
            self.flat_gain(self.m,extreme)
            _,_,mask=self.m(x,return_mask=True)
            # 低频逐位等于 bias，高频按 float32 容差；均未被任何界截断。
            torch.testing.assert_close(mask[:,0,:128],
                torch.full_like(mask[:,0,:128],extreme),atol=0,rtol=0)
            torch.testing.assert_close(mask[:,0,128:],
                torch.full_like(mask[:,0,128:],extreme),atol=ERB_ATOL,rtol=ERB_RTOL)

    def test_mask_stats_probe(self):
        x=torch.randn(1,2,2,256,3,dtype=torch.double)
        _,_,mask=self.m(x,return_mask=True)
        stats=self.m.mask_stats(mask)
        self.assertEqual(set(stats),{"低频max","低频mean","高频max","高频mean"})
        self.assertTrue(all(math.isfinite(v) and v>=0 for v in stats.values()))


def oracle_report():
    """独立随机相位机制检验，不复述用户私有数据上的 oracle 数值。"""
    m=SharedTFEnhancerV6LinMask()
    s=m.erb.synthesis_matrix.numpy().astype(np.float64)
    rng=np.random.default_rng(20261029)
    ref=np.exp(1j*rng.uniform(-np.pi,np.pi,(128,200)))
    db=lambda x:float(10*np.log10(np.sum(np.abs(x)**2)/np.sum(np.abs(ref)**2)))
    rows=[]
    for target_db in (-15.0,-27.5,-40.0):
        gain=10**(target_db/20)
        # 即使目标频带增益完全已知，加性修正仍被限制在矩阵 S 的列空间。
        delta=np.linalg.lstsq(s,(gain-1)*ref,rcond=None)[0]
        multiplicative=ref*(s@np.full((m.config.high_bands,200),gain))
        rows.append({"目标衰减dB":target_db,
                     "加性残差oracle上界dB":db(ref+s@delta),
                     "线性乘性掩码达成dB":db(multiplicative),
                     "最大逐bin乘性误差":float(np.max(np.abs(multiplicative-gain*ref)))})
    r={"数据":"固定种子的合成独立随机相位；不是用户真实数据",
       "高频synthesis矩阵秩":int(np.linalg.matrix_rank(s)),
       "高频bin数":int(s.shape[0]),"高频带数":int(s.shape[1]),
       "逐档":rows,
       "说明":"仅验证表达力机制；加性系数可任意缩放，残差缩放因子不改变子空间。"
               "线性掩码无 floor，故深至 -40 dB 仍可达；残余误差为 float32 矩阵存储精度。"}
    for row in rows:
        if abs(row["线性乘性掩码达成dB"]-row["目标衰减dB"])>1e-4:
            raise AssertionError(f"乘性目标不可达: {row}")
        if row["加性残差oracle上界dB"]<=-10:
            raise AssertionError(f"随机相位检验未区分子空间限制: {row}")
    out=Path(__file__).with_name("artifacts");out.mkdir(exist_ok=True)
    (out/"表达力机制验证.json").write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(r,ensure_ascii=False,indent=2))


if __name__=="__main__":
    oracle_report()
    unittest.main()
