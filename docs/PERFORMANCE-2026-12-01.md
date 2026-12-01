# 2026-12-01 持续性能迭代与收敛验证

后续：本文记录的 Rosetta 32 阶 double LU 回退已完成专项修复，最新对照与 ARM64 二进制一致性证明见 [Rosetta LU 修复报告](PERFORMANCE-2026-12-01-ROSETTA-LU.md)。本文保留当时的测量数据。

本轮在 2026-11-30 已优化的工作区上继续迭代，**不是重新对比 Git HEAD 的原始版本**。基线完整头文件快照位于 `build/performance-20261201/baseline/src/`。机器可读数据内包含相对 `464d3b9` 的基线源码补丁及文件哈希，便于重建。

完成八轮候选探索与跨后端复核。保留可验证收益，撤回无稳定收益或有明显回退的候选。公共接口、类型布局、C++20 header-only、核心零堆分配保持不变；未引入依赖、fast-math 或近似数学函数。

## 保留的实现

- **LU 求解与求逆**：16 阶及以上，运行时按连续列更新独立行，向量和多个右端都受益；32 阶及以上的多个右端跳过前导零，有利于单位矩阵右端的求逆。常量求值保留原来的行遍历。回代顺序改变浮点舍入；若列更新产生非有限结果，退回原来的行遍历，避免丢失原来可表示的消减结果。
- **矩阵乘法**：ARM64 的 double、行数和内维均至少 64 时，每次用 32 行局部累加器遍历源列，保留每项原有的零初值和累加顺序。更小尺寸、float、整数、其他架构使用原路径。试验发现 8/16 行分块、float 和 x86 的综合收益不足，因此未扩大启用范围。
- **QR / 最小二乘**：首个反射直接作用于单位阵，省去已知结果的矩阵向量乘法；大于 4 行时直接写出主元列范数，跳过随后会清零的主元列投影。延续上一轮的缩放范数安全条件。
- **对称特征分解**：Jacobi 旋转中，有限的平方使用 `sqrt(1 + theta*theta)`；平方溢出时保留 `hypot` 路径。未保留收益不稳定的对角更新公式简化。
- **高阶 Bezier**：4–32 次曲线在 `[0,1)` 内、控制点绝对值不超过最大有限值的四分之一时，一次验证后使用直接 de Casteljau 插值，应用于求值、联合导数和分割。上端点、外插、极值和非有限控制点保留安全路径。x86 求值/联合导数仅对 4–8 次 float 启用快速归约，其余保留原实现与内联结构；分割另行测量。低阶曲线保留原内联结构。
- **B-spline / NURBS**：合法非空节点区间保证 de Boor 分母严格为正，简化重复判断；单个夹持区间等价于 Bezier，统一计算一次参数并复用归约。节点差溢出仍使用半宽表达式。没有缓存借用数据或增加视图成员。

## 迭代记录与停止依据

| 轮次 | 候选与结果 |
| --- | --- |
| 1 | LU 多右端连续列更新、QR 首反射、Jacobi 常规范数路径；保留。 |
| 2 | 高阶 Bezier 一次边界检查；保留。视锥 SIMD 对混合分布有效，却令内部/相交分布变慢；撤回。 |
| 3 | LU 向量列更新、de Boor 分母简化；保留。通用 8 行矩阵分块、三次曲线边界检查造成回退；撤回。 |
| 4 | 高阶曲线分割、直接写 QR 主元列、求逆跳过前导零；保留。16 阶零前缀动态循环破坏展开，限制到 32 阶以上。 |
| 5 | Cholesky/Householder 倒数替换、Jacobi 对角公式简化、混合归一化复用平方范数；无稳定综合收益，全部撤回。 |
| 6 | 单个夹持样条区间、较大矩阵 32 行局部累加；保留有效范围。位运算边界扫描和 float 大矩阵分块收益不稳，撤回。 |
| 7 | 16 行分块比 32 行约慢 10%；NURBS 投影倒数和视锥局部副本无稳定提升，全部撤回。 |
| 8 | 完整跨后端复核发现 x86 大矩阵及部分高阶 double 曲线回退；收窄架构/尺寸范围，恢复低阶与 x86 非稳定收益曲线的原内联结构，再做完整验证；最终 x86 求值快速归约只保留 4–8 次 float。 |

停止判断是：当前测试覆盖、硬件和接口约束下，主要热点已有稳定收益；其余已试候选的收益接近波动、与数据分布相冲突，或在另一后端反转，继续扩大快速路径的证据不足。**这表示本轮通用优化已达到实测收敛，不是所有硬件、编译器和应用的绝对性能上限。** 更激进的专用数据布局、用户批量接口或特定 CPU 调度需要真实应用 profile 支持。

## 测量方法

Apple M4 Max，Apple Clang 17，Release `-O3 -DNDEBUG`，无 fast-math。最终源码分别对基线/当前头文件编译，ARM64/NEON 与 SIMD OFF、x86_64/SSE2 对照；x86 通过 Rosetta 执行，不能替代原生 Intel/AMD 测量。

每进程预热 3 轮、9 组每组 12 轮取中位数，再交替前后进程顺序；ARM64 7 对，其余各 5 对。最终计时在本任务的构建与测试结束后顺序执行。一般批量 65,536，收敛基准矩阵批量 64（64 阶为 16），曲线/样条批量最多 4,096，热点矩阵批量 256。新增收敛基准含 82 个负载；热点 33 项、核心 8 项、扩展 15 项，共 138 项/运行模式。

## 最终 ARM64 结果

单位 ns/项；加速比为旧耗时 / 新耗时。这里的收益是在上一轮优化之上新增的收益。

| 工作负载 | 本轮前 | 本轮后 | 加速比 |
| --- | ---: | ---: | ---: |
| matrix multiply double 64 | 24140.625 | 15324.438 | 1.58× |
| LU vector solve double 32 | 902.995 | 362.577 | 2.49× |
| LU multi solve float 16 | 3471.788 | 1614.693 | 2.15× |
| LU multi solve double 32 | 25248.210 | 10890.191 | 2.32× |
| inverse double 32 | 28533.311 | 11580.566 | 2.46× |
| inverse float 64 | 206997.177 | 46991.104 | 4.41× |
| symmetric eigen double 16 | 29442.763 | 25158.203 | 1.17× |
| Bezier evaluate float 8 | 50.968 | 21.706 | 2.35× |
| Bezier joint double 16 | 617.594 | 142.468 | 4.33× |
| Bezier split double 16 | 653.325 | 211.607 | 3.09× |
| B-spline Bezier span float | 18.771 | 9.442 | 1.99× |
| B-spline Bezier span double | 19.811 | 10.021 | 1.98× |
| QR double 32x4 | 2645.928 | 2365.804 | 1.12× |
| least squares float 8x3 | 120.605 | 95.893 | 1.26× |
| least squares double 64x8 | 2724.107 | 2563.246 | 1.06× |

## 后端复核及回退披露

| 工作负载 | ARM64 | SIMD OFF | x86 / Rosetta |
| --- | ---: | ---: | ---: |
| matrix multiply double 64 | 1.58× | 1.49× | 1.00× |
| LU multi solve double 32 | 2.32× | 2.13× | 1.31× |
| inverse float 64 | 4.41× | 3.78× | 2.27× |
| Bezier evaluate float 8 | 2.35× | 2.21× | 1.95× |
| Bezier joint double 16 | 4.33× | 4.77× | 0.99× |
| B-spline Bezier span float | 1.99× | 2.14× | 1.56× |

完整数据保留所有未改善项目。打包微基准中，未修改的 ARM 8 阶 float 多右端 LU 为 0.87×，SIMD OFF 的 8 阶 double Cholesky 为 0.72×；这些变化不能称为算法收益。独立编译核对这两个内核，以及 8/16 阶 double、32/64 阶 float 矩阵乘法和低阶曲线，归一化汇编完全一致。它们支持代码布局或运行环境影响的解释，但不能保证应用中没有回退。原始不利数据均保留。

单独隔离样条后，一般 float B-spline 求值为 0.99×，导数为 1.11×；单夹持区间为 2.11×。这与完整程序中的主要特例收益一致，也避免将一般求值的小幅波动夸大为收益。

收窄前，x86 大 double 矩阵和高阶曲线存在明显回退。最终保留原路径的 x86 double 5/16 次和 float 16 次曲线，独立汇编已与基线一致；只保留跨轮次稳定的求值快速路径。最后一次调整只改 x86 预处理分支，ARM Release、Debug、SIMD OFF、PARALLEL ON 的预处理输出哈希均完全相同，因此最终 ARM 计时和验证仍对应相同的编译输入。

32 阶 double 单右端 LU 在 x86/Rosetta 为 0.89×，即耗时增加 12.0%；本机 ARM64 对应路径明显加速。应依据应用负载选型；Rosetta 的结果不足以证明原生 x86 的性能排序。本轮没有据此为每个尺寸添加例外分支。

## 验证与兼容性

最终六种配置均通过 **1052 / 1052** 项 CTest：Release/NEON、Debug、SIMD OFF、PARALLEL ON、ASan+UBSan、x86_64/SSE2。包含 1048 个独立命名用例和堆分配、ODR、安装消费、示例检查；本轮新增 9 个命名用例。

新增覆盖：float/double/long double 的 LU、非方形多右端、极值缩放与回代溢出回退、constexpr、65×67 矩阵分块尾部、Jacobi 极大比值、零首列和极大主元的 QR、高阶曲线独立 Bernstein 对照、导数/分割重建、外插与极值、极小/极大节点区间、非夹持单段样条。分配测试新增 LU 多右端、高阶曲线和分割，仍为 **0 次堆分配**。

严格警告和 warnings-as-errors、独立头文件编译、生成用例同步与编译后清单核对均通过。CI 新增收敛基准 smoke；没有在本机运行 Linux GCC、Windows MSVC 或原生 x86。x86 安装消费子工程沿用宿主默认架构。

## 复现和原始数据

[机器可读报告](PERFORMANCE-2026-12-01.json) 保存全部最终对照与逐次中位数、候选轮次对照、收窄前的跨平台回退、独立样条复测及汇编一致性哈希；不只保存加速项目。忽略目录 `build/performance-20261201/` 保留完整 stdout、各阶段源码快照及二进制。`crosscheck/` 是收窄范围前的对照，`final/` 才是最终结果。

```sh
cmake --preset release
cmake --build --preset release --parallel
ctest --preset release --output-on-failure
./build/release/chmath_bench_convergence 65536
./build/release/chmath_bench_convergence 65536 'LU multi solve'
python3 scripts/benchmark_ab.py BEFORE AFTER --repeats 7 --output-dir build/benchmark-ab
python3 scripts/test_inventory.py --build-dir build/release
python3 scripts/generate_extended_tests.py --check
```

重建基线：从 `464d3b9` 提取 `src/`，应用 JSON 的 `baseline.source_patch`；随后用当前 `benchmarks/*.cpp` 和相同编译参数分别编译。头文件哈希见 `baseline.headers` / `final_headers`。性能受编译器、缓存、代码布局和机器负载影响，应用侧应使用自身尺寸和数据复测。
