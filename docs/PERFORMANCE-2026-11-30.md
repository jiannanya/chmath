# 2026-11-30 性能优化与验证

基线为 `464d3b9`。本轮检查批处理、矩阵、数值分解、几何查询和曲线基准，最终保留矩阵–向量乘法、Cholesky 和 Householder 三处优化。公共接口、类型布局、C++20 header-only 和核心零堆分配设计保持不变，没有新增依赖、fast-math 或近似平方根。

## 实现与尺寸选择

- **矩阵–向量乘法**：超过 16 行时按列连续更新独立行，便于自动向量化。每行仍从首个乘积开始、按原列顺序累加，保留常量求值、整数类型和单列负零行为。
- **Cholesky**：超过 16 阶时逐列执行左看分解。每个元素仍按原来的 k 顺序减去乘积；列系数和对角值提升到内层循环之外，减少重复读取并帮助编译器向量化。复用返回矩阵的下三角工作区，上三角仍为零，缩放、对称性和容差判定保持原策略。
- **Householder**：超过 4 行时，利用向量已除以最大绝对分量、范数不溢出也不下溢的条件，通过 `2 * norm * (norm + abs(v[k]))` 求反射向量的平方范数，省去第二次范数归约及零前缀扫描。QR 和最小二乘共用此路径。浮点舍入可能变化；通过重建、正交性、拟合残差、秩亏和极值测试验证。
- **小尺寸继续使用原实现**：探索中 8 阶 Cholesky、x86 仿真下 16 行 float 矩阵–向量乘法出现回退；16 阶 Cholesky 的收益也随平台变化。因此矩阵乘向量和 Cholesky 都采用大于 16 的保守阈值。未保留没有确认收益的视锥查询试验。

## 最终 ARM64 测量

环境：Apple M4 Max，macOS，Apple clang version 17.0.0 (clang-1700.6.4.2)。Release 使用 `-O3 -DNDEBUG`，不设置 `-ffast-math`。旧头文件保存在 `build/performance-20261130/before/src/`，旧版和新版使用完全相同的最终 `benchmarks/hotspots.cpp` 编译。

每进程预热 3 轮，随后 9 组、每组 12 轮，取中位数；前后进程交替顺序运行 7 对，再取进程中位数的中位数。批量长度 65,536，矩阵批量 256。下表单位为 ns/项，加速比为旧耗时 / 新耗时。

| 工作负载 | 优化前 | 优化后 | 加速比 |
| --- | ---: | ---: | ---: |
| least squares float 8x3 | 150.947 | 117.283 | 1.29× |
| least squares double 32x4 | 676.324 | 553.399 | 1.22× |
| least squares double 64x8 | 3049.344 | 2598.728 | 1.17× |
| QR double 8x3 | 217.502 | 186.578 | 1.17× |
| QR double 32x4 | 2624.200 | 2508.952 | 1.05× |
| matvec double 32x32 | 135.173 | 84.066 | 1.61× |
| Cholesky double 32x32 | 4391.371 | 3789.334 | 1.16× |
| Cholesky float 32x32 | 3952.732 | 2988.078 | 1.32× |

完整 30 项热点结果和逐次样本见 [机器可读数据](PERFORMANCE-2026-11-30.json)。该文件同时保留核心、扩展、标量、x86 和并行测量，未只保存加速项目。16 行／阶的探索收益不计入最终版本。

## 回归对照与测量限制

- 原有核心 8 项、扩展 15 项各交错测量 7 对，耗时中位数变化的绝对值最大约 2.7%。包含小矩阵、四元数、向量、SoA、Bezier 和光线包围盒查询。这些路径没有实现改动，不计为本轮加速收益。
- SIMD OFF 的最终热点交错测量 5 对。32×32 double 矩阵–向量乘法约快 1.61×，32×32 double Cholesky 约快 1.12×，8×3 float 最小二乘约快 1.28×；收益不依赖显式 SIMD 开关。
- x86_64 / SSE2 最终交错测量 5 对。32×32 double 矩阵–向量乘法约快 1.31×，32×32 float 矩阵–向量乘法约快 1.55×。这是 Rosetta 仿真数据，不能代替原生 Intel/AMD 的性能结论。
- 并行批处理以 1,048,576 项交错测量 3 对，原始结果一并保留。本轮未修改并行调度或批处理内核，不据其波动声称并行加速。
- 探索期间机器上存在其他基准进程，一些未修改的工作负载也出现明显波动；所有最终计时均在本任务的构建和测试结束后顺序执行。调度、缓存和二进制布局仍可能影响微基准。独立编译的 16×16 LU 前后汇编逐字节相同（SHA-256 `0079f0c7407270590e481a62545727d923bc1baa64a27be3cf2369f9035663c5`），因此不将热点程序中 LU 的计时差异归因于算法优化。最终热点程序中，保留原实现的 ARM double 8 阶及 float 16 阶 Cholesky 分别约慢 22% 和 18%，而 SIMD OFF 的对应变化约为慢 1% 和快 5%；x86 double 16 阶也约慢 14%。进一步核对 ARM double 8/16 阶和 float 16 阶 Cholesky，去掉局部标签编号与注释后的汇编指令完全一致。这支持代码布局或运行环境影响计时的解释，但不能据此保证所有应用没有回退；这些结果均原样保留。

## 正确性验证

最终代码在以下六种配置中均通过 **1043 / 1043** 项 CTest：

| 配置 | 结果 |
| --- | --- |
| ARM64 Release / NEON | 全部通过 |
| ARM64 Debug | 全部通过 |
| ARM64 Release / SIMD OFF | 全部通过 |
| ARM64 Release / PARALLEL ON | 全部通过 |
| ARM64 Debug / ASan + UBSan | 全部通过 |
| x86_64 Release / SSE2，Rosetta 执行 | 全部通过 |

1043 项包括 1039 个独立命名用例及堆分配、ODR、安装消费、示例检查。本轮新增 7 个命名用例，覆盖矩形与大尺寸矩阵–向量乘法、常量求值、消减与次正规数、负零、NaN/Inf、Cholesky 重建与上三角零值、正定性和容差、缩放 QR 的重建/正交性以及最小二乘解。包含 float、double 和 long double。

分配计数新增 32×32 Cholesky、QR、最小二乘和矩阵–向量路径，仍为 **0 次堆分配**。所有项目目标启用严格警告和 warnings-as-errors；独立头文件编译、生成用例同步、编译后测试清单核对均通过。新增 dense 基准还检查全部输出的乘积和 Cholesky 重建。

本机未执行 Linux GCC、Windows MSVC 或原生 x86 硬件测试。现有 CI 会自动收集新增用例并执行热点基准。x86 主测试和独立头文件为 x86_64，安装消费子工程沿用宿主默认 ARM64 设置。

## 复现

完整日志、旧版头文件和基准二进制位于忽略目录 `build/performance-20261130/`。最终热点数据目录为 `accepted/arm`、`accepted/scalar`、`accepted/x86`；核心、扩展和并行数据位于 `final/` 的对应子目录。`verified/`、`hoisted-*`、`prototype/` 和 `geometry-prototype/` 为探索版本，不作为最终性能表依据。

```sh
cmake --preset release
cmake --build --preset release --parallel
ctest --preset release --output-on-failure
python3 scripts/benchmark_ab.py build/performance-20261130/before/chmath_bench_hotspots build/release/chmath_bench_hotspots --count 65536 --repeats 7 --output-dir build/benchmark-ab
python3 scripts/test_inventory.py --build-dir build/release
python3 scripts/generate_extended_tests.py --check
```

重新建立基线时，从 `464d3b9` 提取 `src/`，用当前最终版本的 `benchmarks/hotspots.cpp`、同一个编译器及相同参数分别编译旧／新头文件。其他配置使用 `debug`、`scalar`、`parallel`、`sanitize` 预设；x86 使用独立目录和 `-DCMAKE_OSX_ARCHITECTURES=x86_64`。
