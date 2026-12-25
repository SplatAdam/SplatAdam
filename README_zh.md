[![SplatAdam · 面向大规模高斯泼溅的零漂移稀疏优化](docs/assets/banner.png)](https://splatadam.github.io/SplatAdam/?lang=zh)

[中文项目页](https://splatadam.github.io/SplatAdam/?lang=zh) · [论文 arXiv:2612.37051](https://arxiv.org/abs/2612.37051) · [视频](https://splatadam.github.io/SplatAdam/?lang=zh#video) · [交互实验](https://splatadam.github.io/SplatAdam/?lang=zh#method) · [实验记录](reports/README.md) · [接入指南](docs/integration_zh.md) · [MIT 许可证](LICENSE) · [English](README.md)

## 平衡坐标，让高斯的落点提前可知

**假如从现在开始梯度一直为零，Adam 最终会把高斯移到哪里？** 我们根据当前的一、二阶矩和已知的学习率计划，对余下的全部位移解析求和。SplatAdam 直接存储这个终点，称为**平衡坐标**。

冻结参数会把高斯留在最后一次观测的位置。平衡坐标则提前计入了动量尚未走完的位移。我们证明，在精确算术、$\epsilon=0$ 的几何更新中，任意连续零梯度区间内，平衡坐标保持不变。

$$
z_t=x_t-F_t\frac{m_t}{\sqrt{v_t}},\qquad
g_t=0\quad\Longrightarrow\quad z_t=z_{t-1}.
$$

这解决了高斯泼溅中的一个依赖关系。渲染器需要先知道位置，才能判断可见性。有了平衡坐标，渲染器可以在确定活跃集合前直接读取几何。下次有新梯度时，再修正这个终点。

[交互推导](https://splatadam.github.io/SplatAdam/?lang=zh#proof) · [完整证明与适用条件](docs/proof.md) · [CPU 验证代码](examples/zero_drift.py)

## SMBU 航拍重建对比

从六个未参与训练的航拍视角，对比 Dense Adam 和 SplatAdam 在 2DGS 和 3DGS 中的重建效果。两幅重建图同步放大同一区域，PSNR 按各视角的全图计算。

<p align="center">
  <a href="https://splatadam.github.io/SplatAdam/?lang=zh#video">
    <picture>
      <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/SplatAdam-aerial-zh.jpg">
      <img src="docs/assets/SplatAdam-aerial-zh.webp" width="800" alt="观看 SMBU 航拍重建对比，查看全图 PSNR、优化器单步耗时、训练总时长和峰值显存">
    </picture>
  </a>
  <br>
  <a href="https://splatadam.github.io/SplatAdam/?lang=zh#video"><b>▶ 播放视频（25 秒）</b></a> &nbsp;·&nbsp;
  <a href="https://splatadam.github.io/SplatAdam/assets/SplatAdam-aerial-zh.mp4">MP4（7.2 MB）</a>
</p>

## 24 GiB 分配上限，单卡训练 2400 万个高斯

在 SMBU 全场景上，分辨率为 2736 × 1824，不做空间分块。比较各自完成训练的最大实测规模，SR-BF16 比分块更新的 Dense Adam **多容纳 600 万个高斯，增加约 33%**。

| 3DGS · 1 万步 | 完成训练的高斯数 | 峰值分配显存 | 训练时间 |
| --- | ---: | ---: | ---: |
| 分块 Dense Adam | 1800 万 | 20.46 GiB | 1848.7 秒 |
| SplatAdam FP32 | 2100 万 | 20.10 GiB | 1831.1 秒 |
| **SplatAdam SR-BF16** | **2400 万** | **20.74 GiB** | **1767.6 秒** |

另一组 2DGS 压力实验以 2500 万面元为目标。Dense Adam 在 2185 万时显存不足，SR-BF16 以 **2435 万面元**完成训练，峰值分配 **19.75 GiB**。

两组实验都在改装版 48 GB RTX 4090 上，把 PyTorch 分配器上限设为 24 GiB。普通 24 GB 显卡的整进程占用尚未验证。[容量与显存不足记录](reports/smbu_capacity.csv) · [滑动对比看台细节](https://splatadam.github.io/SplatAdam/?lang=zh#compare)

## 固定场景规模后，能省多少显存和时间？

| 实验 | 对照 | 结果 |
| --- | --- | --- |
| [固定 2833 万个高斯](reports/smbu_capacity.csv)，500 万像素，无显存限制 | Dense Adam（foreach）→ SR-BF16 | 峰值分配显存从 36.93 降到 29.44 GiB，**节省 7.49 GiB**。训练时间缩短 31.6%，PSNR 下降 0.011 dB。 |
| [SMBU](reports/smbu_15m.csv)，1500 万面元，紧凑梯度 2DGS | 分块 Adam → FP32 | **端到端训练加速 3.30 倍**，从 2004.3 秒到 606.9 秒，PSNR 提升 0.133 dB。 |
| [平谷](reports/megascale_pinggu_10m.json)，1085 万高斯，平均可见率 1.178% | 融合版 Adam → pooled | **优化器状态减少 79.7%**，峰值分配显存减少 28.2%。优化器单步加速 12.0 倍，微调循环加速 1.99 倍。 |

SMBU 的紧凑梯度实验需要专用渲染器。[查看实验条件、其他场景结果和适用边界](reports/README.md)

## 先用 CPU 跑 20 步

需要 Python 3.9+ 和 PyTorch 2.0+。优化器为纯 PyTorch 实现，无需额外编译 CUDA 扩展。

```bash
git clone https://github.com/SplatAdam/SplatAdam.git
cd SplatAdam
python -m pip install .
python examples/zero_drift.py
python examples/minimal_standalone.py
```

**第 1 步就算出第 20 步的位置。** 第一个实验只给一次梯度。SplatAdam 第 1 步就得到 **0.469667**，Dense Adam 从 0.900000 开始，经过 19 步才到达同一终点。第二个实验在第 12 步加入新观测，此时各自位置不同，得到的梯度和最终位置也会不同。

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

## 许可证

SplatAdam 采用 [MIT 许可证](LICENSE) 发布。第三方代码和数据集遵循各自的许可证。
