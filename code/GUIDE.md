## Fusion 训练

在项目根目录运行：

```powershell
python code/train/train_gme.py --config code/config/BLCA/gme.yml
python code/train/train_gme.py --config code/config/UVM/gme.yml
```

`mean_fusion_warm_start: true`：Stage 1 等权融合训练 projector 和 classifier，
Stage 2 继承两个组件后联合训练 projector、router、classifier。
`false`：跳过 Stage 1，从随机初始化直接训练 Stage 2。

路由器仅使用各 FM 自身的切片平均描述；最后一层置零，实现等权起步。
训练仅使用分类交叉熵。内外层均按患者划分。
阶段内以 AUC 优先、AUPRC 破平选 checkpoint；启用 warm start 时，
两阶段之间比较 S=(AUC+AUPRC)/2，打平保留 Stage 1。
outer test 仅用于最终报告，不重训 inner validation。

完整流程及输出说明见 [GME README](train/gme/README.md)。

## 对照方法与多卡训练

```powershell
python code/train/train_offline_fusion_baselines.py --config code/config/BLCA/offline_fusion_baselines.yml
python code/train/launch_fold_parallel.py --config code/config/UVM/fold_parallel.yml
```

多卡启动器按折分配 GPU；运行前核对启动配置中的 train_config 路径。

## ELF方法
官方权重地址：
contrast_method\ELF\checkpoints\elf_slide_encoder.pth
依次提取五组ELF slide embedding:
powershell -ExecutionPolicy Bypass -File .\contrast_method\ELF\feature_extract.ps1
然后直接评估：
i:\Anaconda\anaconda3\envs\Pytorch\python.exe .\contrast_method\ELF\evaluation\uvm\evaluate_elf_uvm.py --config .\code\config\UVM\elf.yml
