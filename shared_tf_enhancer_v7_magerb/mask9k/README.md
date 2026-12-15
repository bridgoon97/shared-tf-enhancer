# V7 XL 双麦 4k Mask 架构筛选

执行顺序与判据见[五组任务单](../../specs/V7XL-Mask-9k_低信噪比五组架构消融.md)。
本包独立于生产配置。用仓库根目录作为工作目录。
安装上一级目录 requirements.txt 中的依赖。执行回归。

```bash
python -m unittest discover -s shared_tf_enhancer_v7_magerb -t . -v
```

## 1. 准备校准数据

内网适配层提供三个迭代器。每个迭代器只返回归一化后的浮点输入。
按语句分组，确保三份训练清单没有交集。保存清单哈希。
整谱为 `[B,2,2,256,T]`，麦序为 FB、VPU。也支持低频 `[B,4,128,T]`。
去掉直流频点，保留奈奎斯特频点。先去掉补零帧。

```python
import json
from pathlib import Path
import torch
from shared_tf_enhancer_v7_magerb.mask9k.lps import sample_training, select
from shared_tf_enhancer_v7_magerb.mask9k.prepare import prepare

# work 为内网新目录。三个迭代器与 user_ckpt 由内网管线提供。
work = Path(work)
work.mkdir(parents=True, exist_ok=False)
a = sample_training(fit_batches, seed=42)
b = sample_training(tune_batches, seed=43)
choice, history = select(a, b)
(work/"选择.json").write_text(json.dumps([choice, history], ensure_ascii=False))
c = sample_training(check_batches, seed=44)
torch.save(a, work/"fit.pt")
torch.save(c, work/"check.pt")
prepare(user_ckpt, work/"fit.pt", work/"check.pt", work/"init", **choice)
```

上例在单独的 CPU 进程执行。也可用命令行复现已选定的分位数。
下例仅适用于默认分位通过的情况。目标目录必须尚未创建。

```bash
python -m shared_tf_enhancer_v7_magerb.mask9k.prepare "$CKPT" "$FIT" "$CHECK" "$OUT" --ref-q 0.90 --clip-q 0.999
```

原权重须含 `architecture="V7MagERB"`、`config` 和 `model`。
仅接收与 `config_v7xl_4k_mask.yaml` 对应的未折叠权重。
内网原件若有额外包装，先另存标准副本。禁止忽略缺失键。
生成的五个起点均带组名。T4p 还携带固定校准值。
`audit.json` 保存来源哈希、复核结果与起点误差。

## 2. 接入训练

每组单独启动。五组取值为 `T0 T4p T2 T1 GTG1`。
`criterion` 沿用原权重训练损失，签名见上一级 training.py。
每批返回字典。必填 `inputs` 和 `target`。
目标形状为 `[B,2,256,T]`。可选 `lengths` 和 `normalization_scale`。
将有效帧数裁齐。不要把清单元数据传入模型。
每个迭代器至少提供 9000 批。每个全局更新只消费一批。

```python
from shared_tf_enhancer_v7_magerb.mask9k import restore
from shared_tf_enhancer_v7_magerb.mask9k.finetune import run

torch.manual_seed(42)
data = torch.load(work/"init"/f"{arm}.pt", weights_only=True, map_location="cpu")
model = restore(data).to(device)
# 多卡时在此封装 DistributedDataParallel。各进程传入自己的数据分片。
# 重新设置数据随机源。按固定清单生成 batches，记录批次哈希。
torch.manual_seed(42)
run(model, criterion, batches, work/"train", log=log_step)
```

`log_step(step, rates, metrics)` 由主进程记录学习率、损失与梯度范数。
每个保存点都含模型、组名、步数、校准参数和训练器状态。
若原管线需要梯度累积，沿用内网更新循环来保持有效批量。
使用 `parameter_groups` 和相同学习率曲线。只按全局更新计步。
本包不包含私有数据加载器、训练标签或实际权重。

## 3. 逐帧验证和试听

```python
from shared_tf_enhancer_v7_magerb.mask9k.export import export
from shared_tf_enhancer_v7_magerb.mask9k.diagnostics import listen_views

saved = torch.load(work/"train"/arm/"9000.pt", weights_only=True, map_location="cpu")
net = restore(saved).eval()
report = export(net, work/"graphs", sample=sample31)
with torch.no_grad():
    y, state = net(x)
    original, low_only, common_high = listen_views(y, b0_y)
```

`sample31` 使用 CPU 单精度复谱，形状为 `[1,2,2,256,31]`。
`x` 与 `b0_y` 来自同一条输入和原始基线输出。
单帧图接收低频特征、高频幅度、参考单位相位和扁平状态。
推理时只在图外调用 `net.features(low_ri)`。
T4p 最后两路依次为 FB 和 VPU 的对数功率谱。
数字信号处理器按导出 JSON 的每麦常数执行相同的缩放和硬截断。
训练和整段验证直接传原始四路低频实虚部。不要重复计算特征。

状态布局为四块原始状态依序展平，再追加该组历史。
T1 追加两帧低频输入，T2 追加两帧末块低频特征。
两者均按通道、频点、时间顺序展开，最旧帧在前。
GTG1 追加 48 维状态。每条新语句调用 `net.initial_state(B)`。
单帧图仅支持批量 1。不要在组间或语句间复用状态。
导出检查覆盖算子和 31 帧连续输出。芯片时延仍需单独编译验证。
