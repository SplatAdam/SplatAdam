[![SplatAdam · 面向大规模高斯泼溅的零漂移稀疏优化](docs/assets/banner.png)](https://splatadam.github.io/SplatAdam/?lang=zh)

[中文项目页](https://splatadam.github.io/SplatAdam/?lang=zh) · [交互实验](https://splatadam.github.io/SplatAdam/?lang=zh#method) · [实验记录](reports/README.md) · [接入指南](docs/integration_zh.md) · [English](README.md)

**梯度归零后，为什么高斯还在动？** Adam 的历史动量仍会改变高斯的位置。下一张相机图像能否看到它，恰好取决于这个位置。如果每次渲染前都要先更新所有高斯，大场景的稀疏性就很难利用。

**SplatAdam** 在最后一次有梯度时，提前算出「假如之后的梯度一直为零，这个高斯最终会去哪里」，并存储这个平衡坐标。直到下一次观测，渲染器都可以直接读取它。几何参数按需更新，不透明度保留稠密 Adam，球谐外观只维护二阶矩。

## 三个值得分别看的数字

| 场景 | 对照 | 结果 |
| --- | --- | --- |
| [11 个公开 3DGS 场景](reports/public_3dgs_30k.csv)，各 3 万步 | Dense Adam → FP32 | 平均训练时间 **缩短 17.6%**，从 1,024 秒到 844 秒。平均 PSNR 从 28.135 到 28.180 dB。 |
| [SMBU](reports/smbu_15m.csv)，1500 万面元，紧凑梯度 2DGS | 分块 Adam → FP32 | 端到端训练 **加速 3.30 倍**，从 2,004.3 秒到 606.9 秒。PSNR 提升 0.133 dB。 |
| [平谷](reports/megascale_pinggu_10m.json)，约 1085 万个高斯，平均可见率 1.178% | 融合版 Adam → pooled | 优化器单步 **加速 12.0 倍**，从 26.56 到 2.21 毫秒。微调循环 **加速 1.99 倍**，从 48.60 到 24.46 秒。 |

稀疏更新更适合单视角只覆盖少量高斯的大场景。11 个公开场景中有 9 个训练更快，playroom 和 counter 更慢。SMBU 的实验依赖紧凑梯度渲染器，只打标准补丁无法重现该配置。[查看实验条件](reports/README.md) · [滑动对比重建细节](https://splatadam.github.io/SplatAdam/?lang=zh#compare)

## 先用 CPU 跑 20 步

需要 Python 3.9+ 和 PyTorch 2.0+。优化器为纯 PyTorch 实现，无需额外编译 CUDA 扩展。

```bash
git clone https://github.com/SplatAdam/SplatAdam.git
cd SplatAdam
python -m pip install .
python examples/zero_drift.py
python examples/minimal_standalone.py
```

在[第一个例子](examples/zero_drift.py)中，第 1 到 11 步之间，Dense Adam 从 **0.900000 移到 0.564344**，SplatAdam 始终停在 **0.469667**。第 12 步两者在各自位置重新计算梯度，之后的训练轨迹和最终位置可以不同。

## 接入训练

| 框架 | 示例 | 最小补丁 |
| --- | --- | --- |
| Graphdeco 3DGS | [attach_3dgs](examples/example_3dgs.py) | [train.py](patches/3dgs_graphdeco.patch) |
| 官方 2DGS | [attach_2dgs](examples/example_2dgs.py) | [train.py](patches/2dgs_official.patch) |
| gsplat v1.5.3 | [attach_gsplat](examples/example_gsplat.py) | [simple_trainer.py](patches/gsplat_simple_trainer.patch) |

保留各框架自己的渲染器依赖。建议从 **`fp32`** 开始。三阶球谐、59 通道 3DGS、共用时间戳时，每个高斯的优化器状态从 Dense Adam 的 472 B 降到 284 B。`sr_bf16` 用随机舍入减至 188 B。`pooled` 采用 SHrank 的共享二阶矩，减至 96 B。

**79.7%** 是 pooled 模式的优化器状态降幅。训练峰值还含模型、梯度和渲染缓存。在平谷实验中，峰值分配显存从 13.49 到 9.69 GiB，降低 **28.2%**。[估算自己的状态显存](https://splatadam.github.io/SplatAdam/?lang=zh#memory)

## 检查正确性，在自己的 GPU 上实测

```bash
python tests/test_equivalence.py
python tests/test_lifecycle.py
# 以下需要 CUDA，仅测合成数据的优化器单步
python examples/benchmark_speedup.py --scales 1000000 --active-fracs 0.20 0.05 --json-out bench_result.json
```

[中文接入指南](docs/integration_zh.md)包含可见性审计、自定义模型、断点迁移与兼容性说明。[提交实测反馈](https://github.com/SplatAdam/SplatAdam/issues)时请注明 GPU、框架版本、高斯规模、活跃比例和计时范围。

共享球谐方差参考 SHrank，低精度状态参考 HiGS 和随机舍入相关工作。感谢 3DGS、2DGS 与 gsplat 开发者。SMBU 局部图来自 GauU-Scene V2，蓝色校园点云是程序生成的示意图。

此版本暂未指定许可证。
