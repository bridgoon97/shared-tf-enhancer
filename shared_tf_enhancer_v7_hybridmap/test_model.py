"""V7HybridMap 数值、训练、因果和资源机制验证。"""
import unittest
from dataclasses import replace
import torch
from .model import Config, SharedTFEnhancerV7HybridMap, FrameExport, fold_bn


class Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(29)

    def test_train_backward_and_fold(self):
        m=SharedTFEnhancerV7HybridMap().train()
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
                m=SharedTFEnhancerV7HybridMap(replace(Config(),num_mics=mics,pattern=pattern)).eval()
                x=torch.randn(1,mics,2,256,7)
                initial=torch.randn_like(m.initial_state())
                y,s=m(x,initial)
                a,ss=m(x[...,:2],initial);b,ss=m(x[...,2:],ss)
                torch.testing.assert_close(y,torch.cat((a,b),-1),atol=2e-6,rtol=2e-5)
                torch.testing.assert_close(s,ss,atol=2e-6,rtol=2e-5)
                for unfold_gru, opt in ((False, True), (False, False), (True, False)):
                    folded=fold_bn(m, fold_scale=opt)
                    deploy=FrameExport(folded, unfold_gru=unfold_gru, use_freq_gemm=opt); ss=initial; parts=[]
                    for t in range(7):
                        y1,ss=deploy(x[...,t:t+1].reshape(1,2*mics,256,1),ss)
                        parts.append(y1)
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
        native=SharedTFEnhancerV7HybridMap().double().eval()
        framed=FrameExport(fold_bn(native))
        x=torch.randn(1,2,2,256,2,dtype=torch.double,requires_grad=True)
        xx=x.detach().clone().requires_grad_()
        y,_=native(x); state=framed.model.initial_state();parts=[]
        for i in range(2):
            yy,state=framed(xx[...,i:i+1].reshape(1,4,256,1),state);parts.append(yy)
        yy=torch.cat(parts,-1)
        y.square().mean().backward();yy.square().mean().backward()
        torch.testing.assert_close(x.grad,xx.grad,atol=1e-10,rtol=1e-8)
        # 折叠改变了 BN/Conv 参数化，只比较未改变的参数及输入梯度。
        # time_norm 被吸收后整个模块消失，gru 的输入投影 weight_ih/bias_ih
        # 被 BN 的仿射改写，这三者在折叠后不存在对应物。
        absorbed=(".freq.",".channel.",".time_norm.",".gru.weight_ih_l0",".gru.bias_ih_l0")
        deployed=dict(framed.model.named_parameters())
        for name,a in native.named_parameters():
            if not any(k in name for k in absorbed):
                torch.testing.assert_close(a.grad,deployed[name].grad,atol=1e-10,rtol=1e-8)
        self.assertFalse(any(".time_norm." in n for n in deployed),"time_norm 应已被完全吸收")

    def test_block_gru_step_equals_cudnn_gru(self):
        """Block.frame() 手展开的 GRU 门必须逐步等于 nn.GRU。

        这是全包里唯一一处训练/部署各有一份实现的地方：部署侧选择把门投影
        写成逐频点 1×1 卷积（规格推荐的形式），训练侧需要融合 GRU 的吞吐。
        不是因为 GRU 算子被禁——平台支持 seq_len=1 的 GRU，见 README。
        端到端等价测试能发现偏离，但定位到 Block 这一层更快。
        """
        from .model import fold_bn
        m=SharedTFEnhancerV7HybridMap().double().eval()
        c=m.config
        block=fold_bn(m).blocks[c.pattern[0]]
        z=torch.randn(1,c.dim,c.num_freqs,6,dtype=torch.double)
        h=torch.randn(1,c.hidden_dim,c.num_freqs,1,dtype=torch.double)
        reference,ref_state=block(z,h)
        state=h;parts=[]
        for t in range(z.shape[-1]):
            out,state=block.frame(z[...,t:t+1],state)
            parts.append(out)
        torch.testing.assert_close(reference,torch.cat(parts,-1),atol=1e-12,rtol=1e-10)
        torch.testing.assert_close(ref_state,state,atol=1e-12,rtol=1e-10)

    def test_single_state_tensor_interface(self):
        """状态是单一张量：部署图 2 入 2 出，每帧 4 次 DMA。"""
        m=SharedTFEnhancerV7HybridMap().double().eval()
        c=m.config
        st=m.initial_state(2)
        self.assertEqual(tuple(st.shape),(2,c.hidden_dim*len(c.pattern),c.num_freqs,1))
        self.assertEqual(len(m.split_state(st)),len(c.pattern))
        for part in m.split_state(st):
            self.assertEqual(tuple(part.shape),(2,c.hidden_dim,c.num_freqs,1))
        # 拆分再拼回必须逐位还原
        torch.testing.assert_close(torch.cat(m.split_state(st),dim=1),st,atol=0,rtol=0)
        # 单张量状态下整段前向与流式一致
        x=torch.randn(1,2,2,256,5,dtype=torch.double)
        init=torch.randn_like(m.initial_state())
        y,s1=m(x,init)
        a,s2=m(x[...,:2],init); b,s2=m(x[...,2:],s2)
        torch.testing.assert_close(y,torch.cat((a,b),-1),atol=1e-12,rtol=1e-10)
        torch.testing.assert_close(s1,s2,atol=1e-12,rtol=1e-10)

    def test_erb_encode_single_implementation(self):
        """部署适配器必须复用 erb.encode，不得自带一份 ERB 压缩。"""
        import inspect
        source=inspect.getsource(FrameExport.forward)
        self.assertIn("erb.encode",source)
        self.assertNotIn("analysis_matrix",source,"部署路径不得内联 ERB 压缩")
        m=SharedTFEnhancerV7HybridMap().double().eval()
        x=torch.randn(1,4,256,1,dtype=torch.double)
        # 扁平通道布局与训练布局经同一 encode 得到同一结果。
        flat=m.erb.encode(x)
        shaped=m.erb.encode(x.reshape(1,2,2,256,1))
        torch.testing.assert_close(flat,shaped.reshape(1,4,m.config.num_freqs,1),atol=0,rtol=0)

    def test_sharing_and_state_effect(self):
        # 显式用 AA vs AB：本测试验证的是权重共享语义本身，
        # 不应随 config 默认 pattern（容量档已改为 ABCD）而失效。
        tied=SharedTFEnhancerV7HybridMap(replace(Config(),pattern="AA")).eval()
        other=SharedTFEnhancerV7HybridMap(replace(Config(),pattern="AB")).eval()
        other.encoder.load_state_dict(tied.encoder.state_dict())
        other.low_head.load_state_dict(tied.low_head.state_dict())
        other.high_head.load_state_dict(tied.high_head.state_dict())
        for block in other.blocks.values():block.load_state_dict(tied.blocks["A"].state_dict())
        x=torch.randn(1,2,2,256,3)
        y,s=tied(x);yy,ss=other(x)
        torch.testing.assert_close(y,yy);torch.testing.assert_close(s,ss)
        y.square().mean().backward();yy.square().mean().backward()
        for name,p in tied.blocks["A"].named_parameters():
            expected=sum(dict(b.named_parameters())[name].grad for b in other.blocks.values())
            torch.testing.assert_close(p.grad,expected,atol=2e-6,rtol=2e-5)
        H=tied.config.hidden_dim
        for depth in range(2):
            state=tied.initial_state().clone()
            state[:,depth*H:(depth+1)*H]=torch.randn_like(state[:,depth*H:(depth+1)*H])
            altered,_=tied(x,state)
            self.assertGreater((altered-y).abs().max().item(),1e-5)



if __name__=="__main__":unittest.main()
