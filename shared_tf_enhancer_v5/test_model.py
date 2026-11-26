"""V5 数值、训练、因果和资源机制验证。"""
import unittest
from dataclasses import replace
import torch
from .model import Config, SharedTFEnhancerV5, FrameExport, fold_bn


class Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(29)

    def test_train_backward_and_fold(self):
        m=SharedTFEnhancerV5().train()
        opt=torch.optim.AdamW(m.parameters(),lr=1e-3)
        x=torch.randn(2,2,2,256,5)
        target=torch.randn(2,2,256,5)
        initial=m.encoder.weight.detach().clone()
        for _ in range(2):
            opt.zero_grad(); y,_=m(x)
            (y-target).square().mean().backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))
            opt.step()
        self.assertGreater((initial-m.encoder.weight).abs().max().item(),0)
        m.eval(); folded=fold_bn(m)
        self.assertFalse(any(isinstance(v,torch.nn.BatchNorm2d) for v in folded.modules()))
        y,s=m(x); yy,ss=folded(x)
        torch.testing.assert_close(y,yy,atol=3e-6,rtol=3e-5)
        torch.testing.assert_close(s,ss,atol=3e-6,rtol=3e-5)

    def test_streaming_frame_adapter_and_causality(self):
        for mics in (2,3):
            for pattern in ("AA","ABAB"):
                m=SharedTFEnhancerV5(replace(Config(),num_mics=mics,pattern=pattern)).eval()
                x=torch.randn(1,mics,2,256,7)
                initial=tuple(torch.randn_like(h) for h in m.initial_state())
                y,s=m(x,initial)
                a,ss=m(x[...,:2],initial);b,ss=m(x[...,2:],ss)
                torch.testing.assert_close(y,torch.cat((a,b),-1),atol=2e-6,rtol=2e-5)
                torch.testing.assert_close(s,ss,atol=2e-6,rtol=2e-5)
                deploy=FrameExport(fold_bn(m)); ss=initial; parts=[]
                for t in range(7):
                    out=deploy(x[...,t:t+1].reshape(1,2*mics,256,1),*ss)
                    parts.append(out[0]);ss=out[1:]
                torch.testing.assert_close(y,torch.cat(parts,-1),atol=3e-6,rtol=3e-5)
                torch.testing.assert_close(s,ss,atol=3e-6,rtol=3e-5)
                future=x.clone();future[...,3:]=torch.randn_like(future[...,3:])*10
                yy,_=m(future,initial)
                torch.testing.assert_close(y[...,:3],yy[...,:3],atol=0,rtol=0)
                # 用户现有 B,M,257,T,2 布局接口与核心输入一致。
                spec=torch.cat((torch.randn(1,mics,2,1,7),x),dim=3).permute(0,1,3,4,2)
                actual,st=m.forward_spec_ri(spec,initial)
                torch.testing.assert_close(y,actual)
                torch.testing.assert_close(s,st)

    def test_frame_and_sequence_gradients(self):
        native=SharedTFEnhancerV5().double().eval()
        framed=FrameExport(fold_bn(native))
        x=torch.randn(1,2,2,256,2,dtype=torch.double,requires_grad=True)
        xx=x.detach().clone().requires_grad_()
        y,_=native(x); state=framed.model.initial_state();parts=[]
        for i in range(2):
            yy,*state=framed(xx[...,i:i+1].reshape(1,4,256,1),*state);parts.append(yy)
        yy=torch.cat(parts,-1)
        y.square().mean().backward();yy.square().mean().backward()
        torch.testing.assert_close(x.grad,xx.grad,atol=1e-10,rtol=1e-8)
        # 折叠改变了 BN/Conv 参数化，只比较未改变的参数及输入梯度。
        deployed=dict(framed.model.named_parameters())
        for name,a in native.named_parameters():
            if ".freq." not in name and ".channel." not in name:
                torch.testing.assert_close(a.grad,deployed[name].grad,atol=1e-10,rtol=1e-8)

    def test_sharing_and_state_effect(self):
        tied=SharedTFEnhancerV5(replace(Config(),pattern="AA")).eval()
        other=SharedTFEnhancerV5(replace(Config(),pattern="AB")).eval()
        other.encoder.load_state_dict(tied.encoder.state_dict())
        other.decoder.load_state_dict(tied.decoder.state_dict())
        for block in other.blocks.values():block.load_state_dict(tied.blocks["A"].state_dict())
        x=torch.randn(1,2,2,256,3)
        y,s=tied(x);yy,ss=other(x)
        torch.testing.assert_close(y,yy);torch.testing.assert_close(s,ss)
        y.square().mean().backward();yy.square().mean().backward()
        for name,p in tied.blocks["A"].named_parameters():
            expected=sum(dict(b.named_parameters())[name].grad for b in other.blocks.values())
            torch.testing.assert_close(p.grad,expected,atol=2e-6,rtol=2e-5)
        for depth in range(2):
            state=list(tied.initial_state());state[depth]=torch.randn_like(state[depth])
            altered,_=tied(x,state)
            self.assertGreater((altered-y).abs().max().item(),1e-5)

    def test_erb_and_residual(self):
        m=SharedTFEnhancerV5().eval()
        x=torch.randn(1,2,2,256,4)
        z=m.erb.encode(x); restored=m.erb.decode(z)
        torch.testing.assert_close(restored[...,:64,:],x[...,:64,:],atol=0,rtol=0)
        with torch.no_grad():m.decoder.weight.zero_();m.decoder.bias.zero_()
        y,_=m(x)
        torch.testing.assert_close(y,x[:,0],atol=0,rtol=0)


if __name__=="__main__":unittest.main()
