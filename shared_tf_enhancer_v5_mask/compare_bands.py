"""从唯一 YAML 派生 B16/B24，导出并审计两档；默认产物为 YAML 配置。"""
from dataclasses import replace, asdict
from pathlib import Path
import json
from .model import load_config, SharedTFEnhancerV5Mask
from .export_onnx import export
from .resource_audit import audit


def main():
    base=load_config()
    root=Path(__file__).with_name('artifacts')
    reports={}
    for bands in (16,24):
        config=replace(base,high_bands=bands,num_freqs=128+bands)
        folder=root if bands==base.high_bands else root/f'b{bands}'
        path=export(config,folder)
        report=audit(path,config)
        report['配置']=asdict(config)
        model=SharedTFEnhancerV5Mask(config)
        report['可训练参数量']=sum(p.numel() for p in model.parameters())
        report['GRU状态FP16字节']=sum(s.numel()*2 for s in model.initial_state())
        (folder/'资源预算.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        if not report['计算预算通过'] or not report['规划内存预算通过']:
            raise AssertionError(f'B={bands} 未通过预算')
        reports[str(bands)]=report
    (root/'两档对比.json').write_text(json.dumps(reports,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({b:{k:r[k] for k in ('可训练参数量','FLOPs每秒音频','规划总内存字节','内存剩余额度字节')} for b,r in reports.items()},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
