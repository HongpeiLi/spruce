<!--
Copyright 2026 Hongpei Li
SPDX-License-Identifier: Apache-2.0
-->

# Presolve CPU / CUDA performance work

2026-09-28；基线 `ae313f09750d8158411779b7f0de1bef9a408adc`，实现分支 `perf/cpu-gpu-presolve`。

## 上游核验

CPU PSLP：`dance858/PSLP` main `3ec7f1b94aa514eb15783fed706a5bd714baf5da`。
HPR-LP-C：`79dbaa3fb082a1b826785d13dcd30d9ba350e056`，包含其 vendored GPU-Presolver-C。
cuPSLP 设计参考 [论文 §3](https://arxiv.org/html/2609.16182v1#S3)。本次实现是在 PreFOS 上重新实现相应执行方式，没有导入 cuPSLP CUDA 源码。

2026-09-28 重新 fetch PSLP 全部 12 个公开分支并检查文件树和 CUDA 符号；没有发现 `.cu`、`.cuh` 或 CUDA kernel。检查的公开 PR 和作者公开仓库也没有定位到 cuPSLP 实现。[作者页面](https://web.stanford.edu/~boyd/papers/cuPSLP.html)只有论文链接。这只说明此次核验的公开版本没有找到实现，不能排除未公开或将来发布在该仓库的版本。

完整比较及版本清单保存在 `/projects/p53143/tqd3850/prefos-research/reports/`。

## 实现

- **CPU 排序**：一次扫描统计 8 个 radix digit 的频率；多线程归并缓存每个排序段当前的 64 位键，避免重复随机访问哈希数组。保留原排序与同键元素次序。
- **GPU 平行行列检测**：长度 `<32`、`32..255`、`>=256` 分别使用 thread、warp、block。长段采用有序多项式哈希合并，保持 modulo 2^32 的串行哈希定义。负的归一化系数先转 `int32_t` 再转 `uint32_t`，避免依赖浮点到无符号整数的越界转换行为。有效键可以覆盖整个 64 位空间；非活动元素用负 ID 表示，排序后压缩，避免 sentinel 与合法键冲突。
- **GPU 传播**：增加中等长度行的 warp 路径。候选阶段保存 activity、误差界、无穷界计数；恢复来源行时复用。已有 CSC 时只查询产生候选的列；没有 CSC 时使用 CSR 的分桶扫描。
- **候选筛选/传输**：只有严格改善输入变量界的候选参与原子更新和来源恢复。较大模型使用有容量上限的 pinned packet；变化过多时回退完整输出。CPU 仍按列顺序处理候选，数值复核、转换日志、证书和 postsolve 流程保持现有设计。
- **输入上传**：所有共享 workspace 的行界、变量界、删行掩码和 candidate map 写入统一经过 host mirror；相同内容不上传，少量变化按合并后的 64 KiB 区间上传，变化较多时完整上传。锥、仿射锥、CSC、结构检测和压缩路径都使用同一入口，避免其他 pass 写入导致镜像失效。
- **资源复用**：共享行/列哈希排序缓冲区与 CUB 临时存储，复用 CUDA events，合并哈希输出同步；传播输出在同一 stream 排队后统一等待。

没有改变公开 C/ctypes ABI 或默认 GPU 开关。新增持久 scratch 和镜像会增加内存：线性传播的 row activity 约 48 bytes/row；镜像约 20 bytes/column + 17 bytes/row；哈希 scratch 约 32 bytes/max(rows,columns)，另有 CUB 临时存储和掩码。Pinned 候选 packet 上限约 256 KiB。

## CPU 测量

Slurm `7768256`，`qnode0014`，GCC 12.4，Release，4 CPU；预热 1 次后 5 次配对运行，baseline/optimized 顺序交替。计时为同一 host CSR 输入到 host reduced model，包含构造和 presolve，不含模型解析、求解和 postsolve。8 个实例的 reduced rows/columns/nnz 全部一致；这不是求解速度测试。

| 模型 | 基线 ms | 优化 ms | 基线/优化 |
|---|---:|---:|---:|
| 30n20b8.mps.gz | 8.464 | 8.444 | 1.002× |
| 8div-n59k10.mps.gz | 47.101 | 42.480 | 1.109× |
| cycle.mps | 10.962 | 10.903 | 1.005× |
| ganges.mps | 3.827 | 3.972 | 0.963× |
| grow7.mps | 0.534 | 0.555 | 0.961× |
| neos-1061020.mps.gz | 34.065 | 33.779 | 1.008× |
| neos-1122047.mps.gz | 97.631 | 89.431 | 1.092× |
| rail507.mps.gz | 59.575 | 58.360 | 1.021× |

这些模型中，整体收益明显小于排序热点本身的收益，小实例约 4% 的回退也保留在表中。一次节点测量不足以判定这些微小差异是系统噪声还是稳定回退。

CPU 排序微基准覆盖 4,096 / 65,536 / 262,144 / 1,048,576 个键，以及随机、低熵、全相同键，预热后 8 次中位数。最终版本单线程加速约 1.27–2.77×，四线程配置约 1.13–2.33×，所有 24 组排序结果 checksum 与基线相同。小于 100,000 个键时原实现与新实现都走单线程。不能把这些倍数当作整体 presolve 加速。

原始数据：`reports/radix-final-{baseline,optimized}-{1,4}.jsonl`、`reports/host-models-cpu.jsonl`（以上 research 目录）。

## 验证和复现

最终 CPU 检查作业 `7768732` 完成：Release 4/4、ASan/UBSan 4/4；100 个随机 box QP、100 个锥 QP、100 个 certificate/ray 差分检查以及 license audit 均通过。CPU 排序基准包含最终的直方图和归并优化。

最终 CUDA 编译作业 `7769032` 已完成；CPU 节点上 4 项测试通过、2 项 CUDA 测试返回 skip，不能据此认定 GPU 正确性或性能通过。GPU 作业 `7768312` 仍在队列中等待资源，申请 `gengpu --gres=gpu:1`。它运行：

1. 原有 CPU/GPU 路径测试、新增 CUDA kernel 测试，以及上述三组 GPU 差分检查。
2. compute-sanitizer 的 memcheck/racecheck。
3. 同一 GPU 上 baseline/optimized 的哈希、传播微基准；包含无变化、稀疏变化和稠密变化。
4. 真实 LP 的 host 输入到 host reduced model 配对测量。

`tests/test_cuda_kernels.cu` 验证行/列长度边界、负归一化系数、空行、删行/dirty 列、共享 scratch、CSC 重建、混合长度传播和来源记录、无穷界、镜像更新、压缩 packet 与 overflow 回退。

构建与测试：

```sh
cmake -S . -B build -DPREFOS_ENABLE_CUDA=ON -DPREFOS_BUILD_TESTING=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 4
ctest --test-dir build --output-on-failure
build/prefos_benchmark_cuda_presolve
```

Quest 上这些命令必须通过 Slurm 的 `srun` 执行，不能在登录节点直接运行。此次 Slurm 脚本、环境、日志和结果在 `/projects/p53143/tqd3850/prefos-research/`，构建和中间产物在 `/scratch/tqd3850/prefos-opt/`。

## 暂未实现的架构方案

HPR 的 folding、批量有冲突的 doubleton 提交、设备端 tape、设备 reduced-model API，以及 cuPSLP 的多轮原位 Gauss–Seidel 提交，不属于以上已经实现的改动。它们会改变恢复依赖或接口，需要独立设计、证明及端到端基准。当前版本保留 Jacobi 输入快照和 CPU 审核/提交，避免以丢失证书或恢复能力换取吞吐量。CPU 的工作队列、脏行更新、分层调度、物化缓存原先已有，本次没有无证据地调整停止阈值或减少化简质量。
