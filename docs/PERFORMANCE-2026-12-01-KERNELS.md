# chmath 性能迭代与回退复核

基线为提交 `f4f15a7`，已包含同日较早的 Rosetta LU 修复。下列数据只计入本次新增收益。Apple M4 Max，Apple Clang 17.0.0，C++20 Release，`-O3 -DNDEBUG`。ARM64 使用 NEON，另测关闭显式 SIMD 和通过 Rosetta 执行的 x86_64/SSE2。

## 实测结果

每种配置运行 142 个核心、扩展、热点和收敛负载。两版使用相同的基准源码、尺寸和固定种子。每进程预热 3 轮，再取 9 组各 12 轮的中位数。前后进程交替运行，ARM64 7 对，其余配置各 5 对。表中耗时单位为 ns/项，倍数为基线耗时除以当前耗时。

| 负载 | ARM64 基线 | ARM64 当前 | ARM64 | SIMD 关 | Rosetta |
| --- | ---: | ---: | ---: | ---: | ---: |
| rotation between | 18.590 | 7.790 | 2.39× | 2.68× | 3.67× |
| frustum float mixed | 12.148 | 1.249 | 9.73× | 9.90× | 12.04× |
| frustum AABB inside | 10.107 | 1.704 | 5.93× | 5.85× | 6.22× |
| frustum AABB rotated mixed | 12.573 | 8.520 | 1.48× | 1.59× | 1.65× |
| frustum AABB perspective mixed | 10.710 | 4.946 | 2.17× | 2.36× | 1.56× |
| LU double 32x32 | 2686.632 | 2300.863 | 1.17× | 1.18× | 1.37× |
| QR double 32x4 | 2697.293 | 2147.217 | 1.26× | 1.10× | 1.29× |
| least squares double 32x4 | 536.228 | 475.613 | 1.13× | 1.15× | 1.16× |
| Cholesky double 32x32 | 3928.128 | 3563.517 | 1.10× | 0.95× | 1.09× |
| symmetric eigen double 8 | 3485.406 | 2652.777 | 1.31× | 1.37× | 1.22× |
| B-spline Bezier derivative double | 14.202 | 10.891 | 1.30× | 1.23× | 0.99× |

- **几何查询**。批量达到 64 个 AABB 时，精确轴对齐的单位平面归并为坐标区间。一般视锥按法向符号为每个有效平面选定两个支撑角点，整批复用。局部工作区最多保存六组选择；串行和并行使用同一内核。另测旋转正交、透视、全内、全外、跨面、混合分布和部分活动平面。1,048,576 项透视分类的端到端加速为 单 worker 1.94×、16 workers 1.84×。
- **旋转**。`rotation_between` 按夹角选用条件良好的半角公式。钝角用 `cross(a, a+b)` 求轴，保留原来的近反向退化阈值及基轴选择顺序。混合、锐角、钝角、近平行、近反向、平行和反向方向各测 float/double。10 万组 ARM64 double 压力样本的最大方向误差从 `6.67e-11` 降到 `1.59e-15`；float 从 `8.08e-3` 降到 `3.73e-6`。四元数分量有末位舍入差异。
- **矩阵与数值分解**。矩阵有限值检查按 16 个元素归约。16 阶及以上 LU 每次沿连续八行累计行尺度，先拒绝非有限值和空行，再复制输入。Jacobi 旋转只更新上三角，收敛检查遇到第一个超差项就结束。差分程序覆盖 3/8/17/32 阶、多个扫描预算和近似对称输入；LU 因子、置换、求解结果、特征值、特征向量、扫描数和收敛标志在 ARM64 与 Rosetta 上分别与各自基线逐位匹配。
- **样条**。节点搜索只覆盖已验证定义域的内部节点，单段的搜索区间为空。右端点继续选择左侧非空区间。用重复节点、相邻浮点数、夹持和非夹持区间比较 B-spline、导数和 NURBS，两个架构分别得到与基线一致的输出哈希。

## 撤回的候选与停止依据

通用矩阵乘法试过标量分块和 packet 分块，较大 double 乘法变慢。LU 多右端的 4/8 行分块、逐列延后更新的分解均未通过多尺寸对照。全局改写有限值检查拖慢部分几何负载；把检查局限在矩阵内有稳定收益。Bezier 的两种向量插值改写加快部分分割，却拖慢另一些求值或样条路径。

视锥的两遍分类、跳过部分角点和复制平面系数均出现输入分布或后端间的取舍。LU 首轮的整矩阵预扫描拖慢了全零矩阵，最后改为八行一组。最终用稠密、对角、置换、零对角、带状、奇异、全零、首行或中间行全零、首尾非有限值复测 16/32/64 阶。这 33 个 LU 负载在 ARM64 上全部快于基线，范围为 1.06–2.84×；Rosetta 为 1.03–7.93×。

将矩阵有限值检查从 16 扩大到 32、进一步拆分主元比率循环、复用 Simpson 递归的中点，也出现收益小或结果随负载反转。停止依据为这些后续候选的边际收益与回退复核结果。生产应用的调用分布、原生 Intel/AMD、Linux GCC、Windows MSVC 均不在本机测量范围内。

## 回退与正确性检查

完整套件里，ARM64 有 9 项速度比低于 0.95，最低为五次 float Bezier 联合求值的 0.905×；关闭 SIMD 后有 3 项，Rosetta 有 0 项。五次 Bezier 和小尺寸数值负载拆成独立程序后，三个运行模式的前后可执行文件分别逐字节相同。独立编译的矩阵乘法、已分解 LU 求解、逐盒分类、批量向量等保护样本也得到相同汇编。

关闭 SIMD 的 32 阶 double Cholesky 在完整套件为 0.948×，缩小到一组数值负载时为 0.961×，单独编译并交错运行七对后为 1.112×。这三组结果都保留。样条在 Rosetta 上多数接近持平。计时反映整份程序的代码布局和共享机器上的运行条件，无法据此保证所有应用均零回退。

六种配置各通过 **1055/1055** 项 CTest，覆盖 ARM64 Release、Debug、SIMD 关、并行开、ASan+UBSan 和 x86_64 Release。严格警告、独立头文件、ODR、安装消费和用例生成同步检查通过。分配测试覆盖新批量内核，报告 **0 次堆分配**。公共接口和类型布局保持兼容。

## 复现

以 Git 基线头文件和当前头文件分别编译同一份当前工作区基准。替换 `hotspots.cpp` 为 `bench.cpp`、`extended.cpp` 或 `convergence.cpp` 可运行对应套件。四个套件的命名负载及补充探针全部保留逐次进程中位数。工作区忽略目录 `build/tuning-next/` 中保存了补充探针源码、候选快照和运行日志。[完整 A/B 数据与哈希](PERFORMANCE-2026-12-01-KERNELS.json)

```sh
mkdir -p build/reproduce-kernels/base
git archive f4f15a7 src | tar -x -C build/reproduce-kernels/base
c++ -std=c++20 -O3 -DNDEBUG -Ibuild/reproduce-kernels/base/src benchmarks/hotspots.cpp -o build/reproduce-kernels/before
c++ -std=c++20 -O3 -DNDEBUG -Isrc benchmarks/hotspots.cpp -o build/reproduce-kernels/after
python3 scripts/benchmark_ab.py build/reproduce-kernels/before build/reproduce-kernels/after --repeats 7 --output-dir build/reproduce-kernels/hotspots
```
