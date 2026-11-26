"""输出表达力、幅相边界和高频抑制可达性验证，不依赖训练结果。"""
from pathlib import Path
import json
import math
import unittest
import numpy as np
import torch
from .model import Config, SharedTFEnhancerV5Mask


class MaskTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        self.m=SharedTFEnhancerV5Mask().double().eval()

    def test_erb_geometry(self):
        erb=self.m.erb
        self.assertEqual(erb.analysis_matrix.shape,(24,128))
        self.assertEqual(erb.synthesis_matrix.shape,(128,24))
        self.assertTrue((erb.synthesis_matrix>=0).all())
        torch.testing.assert_close(erb.synthesis_matrix.sum(1),torch.ones(128,dtype=torch.double))
        x=torch.randn(2,2,2,256,3,dtype=torch.double)
        z=erb.encode(x)
        self.assertEqual(z.shape,(2,2,2,152,3))
        torch.testing.assert_close(z[...,:128,:],x[...,:128,:],atol=0,rtol=0)

    def test_low_full_phase_and_magnitude(self):
        floor=self.m.config.mask_floor
        phase=torch.linspace(-math.pi+1e-4,math.pi-1e-4,128,dtype=torch.double).reshape(1,1,128,1)
        gain=torch.linspace(floor+1e-4,2-1e-4,128,dtype=torch.double).reshape(1,1,128,1)
        amplitude_logit=torch.logit((gain-floor)/(2-floor))
        phase_logit=torch.logit((torch.tan(phase/4)+1)/2)
        logits=torch.cat((amplitude_logit,phase_logit),dim=1).requires_grad_()
        mr,mi=self.m.low_mask(logits)
        torch.testing.assert_close(mr,gain*torch.cos(phase),atol=1e-12,rtol=1e-10)
        torch.testing.assert_close(mi,gain*torch.sin(phase),atol=1e-12,rtol=1e-10)
        (mr.square().sum()+mi.sum()).backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        zero=torch.zeros(1,2,128,1,dtype=torch.double,requires_grad=True)
        a,b=self.m.low_mask(zero)
        (a+b).sum().backward()
        self.assertTrue((zero.grad.abs()>0).all())

    def test_mask_bounds_and_no_additive_bypass(self):
        x=torch.randn(1,2,2,256,4,dtype=torch.double)
        y,_,mask=self.m(x,return_mask=True)
        complex_mask=torch.complex(mask[:,0],mask[:,1])
        self.assertTrue((complex_mask.abs()>=0.05-1e-6).all())
        self.assertTrue((complex_mask[:,:128].abs()<=2+1e-6).all())
        expected=torch.complex(x[:,0,0],x[:,0,1])*complex_mask
        torch.testing.assert_close(torch.complex(y[:,0],y[:,1]),expected)
        torch.testing.assert_close(mask[:,1,128:],torch.zeros_like(mask[:,1,128:]),atol=0,rtol=0)
        # 零参考、非零VPU也不能凭空合成语音：这是乘性路径的边界。
        x[:,0].zero_();out,_=self.m(x)
        torch.testing.assert_close(out,torch.zeros_like(out),atol=0,rtol=0)

    def test_extreme_logits_and_floor(self):
        for value in (-1000.0,0.0,1000.0):
            logits=torch.full((1,2,128,1),value,dtype=torch.double,requires_grad=True)
            mr,mi=self.m.low_mask(logits)
            magnitude=torch.sqrt(mr*mr+mi*mi)
            self.assertTrue(torch.isfinite(magnitude).all())
            self.assertTrue((magnitude>=0.05-1e-12).all())
            self.assertTrue((magnitude<=2+1e-12).all())
            (mr+mi).sum().backward()
            self.assertTrue(torch.isfinite(logits.grad).all())

    def test_high_sigmoid_before_interpolation(self):
        logits=torch.linspace(-6,6,24,dtype=torch.double).reshape(1,1,24,1).requires_grad_()
        gain=0.05+0.95*torch.sigmoid(logits)
        actual=self.m.expand_high_gain(gain)
        expected=torch.einsum('fk,bckt->bcft',self.m.erb.synthesis_matrix,gain)
        torch.testing.assert_close(actual,expected)
        wrong=0.05+0.95*torch.sigmoid(self.m.expand_high_gain(logits))
        self.assertGreater((actual-wrong).abs().max().item(),1e-4)
        self.assertTrue((actual>=0.05-1e-6).all() and (actual<=1+1e-6).all())
        actual.sum().backward();self.assertTrue((logits.grad>0).all())

    def test_low_amplification_and_initial_gain_both_bands(self):
        from dataclasses import replace
        for bands in (16,24):
            model=SharedTFEnhancerV5Mask(replace(Config(),high_bands=bands,num_freqs=128+bands)).double().eval()
            with torch.no_grad():
                model.low_head.weight.zero_()
                model.high_head.weight.zero_()
            x=torch.randn(1,2,2,256,3,dtype=torch.double)
            y,_=model(x)
            torch.testing.assert_close(y,0.95*x[:,0],atol=2e-7,rtol=1e-6)
            with torch.no_grad():
                q=(1.5-0.05)/(2-0.05)
                model.low_head.bias[0]=math.log(q/(1-q))
            y,_=model(x)
            torch.testing.assert_close(y[:,:,:128],1.5*x[:,0,:,:128],atol=2e-7,rtol=1e-6)
            torch.testing.assert_close(y[:,:,128:],0.95*x[:,0,:,128:],atol=2e-7,rtol=1e-6)

    def test_random_phase_high_suppression(self):
        gain=10**(-15/20)
        q=(gain-0.05)/0.95
        with torch.no_grad():
            self.m.high_head.weight.zero_()
            self.m.high_head.bias.fill_(math.log(q/(1-q)))
        x=torch.randn(1,2,2,256,8,dtype=torch.double)
        y,_,mask=self.m(x,return_mask=True)
        torch.testing.assert_close(y[:,:,128:],x[:,0,:,128:]*gain,atol=1e-7,rtol=1e-6)
        ratio=y[:,:,128:].square().sum()/x[:,0,:,128:].square().sum()
        self.assertAlmostEqual(10*math.log10(ratio.item()),-15,places=5)
        torch.testing.assert_close(mask[:,0,128:],torch.full_like(mask[:,0,128:],gain),atol=1e-7,rtol=1e-6)


def oracle_report():
    """独立随机相位机制检验，不复述用户私有数据上的oracle数值。"""
    m=SharedTFEnhancerV5Mask()
    s=m.erb.synthesis_matrix.numpy().astype(np.float64)
    rng=np.random.default_rng(20261029)
    ref=np.exp(1j*rng.uniform(-np.pi,np.pi,(128,200)))
    gain=10**(-15/20)
    # 即使目标频带增益完全已知，加性修正仍被限制在矩阵S的列空间。
    delta=np.linalg.lstsq(s,(gain-1)*ref,rcond=None)[0]
    additive=ref+s@delta
    multiplicative=ref*(s@np.full((m.config.high_bands,200),gain))
    db=lambda x:float(10*np.log10(np.sum(np.abs(x)**2)/np.sum(np.abs(ref)**2)))
    r={"数据":"固定种子的合成独立随机相位；不是用户真实数据",
       "目标衰减dB":-15,"高频synthesis矩阵秩":int(np.linalg.matrix_rank(s)),
       "新ERB加性oracle输出衰减dB":db(additive),"新ERB乘性输出衰减dB":db(multiplicative),
       "最大逐bin乘性目标误差":float(np.max(np.abs(multiplicative-gain*ref))),
       "说明":"仅验证表达力机制；加性系数可任意缩放，0.5因子不改变子空间。"}
    if abs(r["新ERB乘性输出衰减dB"]+15)>1e-5:raise AssertionError("乘性目标不可达")
    if r["新ERB加性oracle输出衰减dB"]<=-10:raise AssertionError("随机相位检验未区分子空间限制")
    out=Path(__file__).with_name("artifacts");out.mkdir(exist_ok=True)
    (out/"表达力机制验证.json").write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(r,ensure_ascii=False,indent=2))


if __name__=="__main__":
    oracle_report()
    unittest.main()
