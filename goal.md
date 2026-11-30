# Atomiverse 与 CP2K 的功能对齐目标

以 CP2K 2026.2 为首个固定参照版本。目标是让用户通过 Atomiverse 的 Frame、方法和 Driver 完成对应的模拟，并在相同物理设置下复现 CP2K 的可观测量。每个里程碑都要列出具体方法、输入范围、输出和验收算例。基准升级时保留旧版本结果并重新核对差异。[CP2K 2026.2 输入手册](https://manual.cp2k.org/cp2k-2026_2-branch/CP2K_INPUT.html) · [Atomiverse 功能与证据索引](docs/roadmap/index.md)

## 实施顺序

| 顺序 | CP2K 对照范围 | 交付物与验收 |
| --- | --- | --- |
| 1 | Quickstep GPW，先做 MGRID | 对齐各层截断能与 Gaussian 乘积分层参数的含义。用下面的可复现实例验证默认值与显式设置。 |
| 2 | Quickstep 的 SCF、Poisson、XC、自旋、占据和 k 点 | 从 RKS、UKS 和周期性 Γ 点扩展到多 k 点、多重网格及边界条件。在同一基组、赝势、电荷与采样下比较总能、逐原子力与应力。已有证据和待补组合见 [DFT 路线图](docs/roadmap/dft.md)。 |
| 3 | MOTION 与 VIBRATIONAL_ANALYSIS | 逐项核对几何和晶胞优化、MD 系综、约束、振动。分别比较终态结构与收敛条件、确定性单步更新与守恒量、振动频率。 |
| 4 | FORCE_EVAL 的其他方法、多尺度及性质计算 | 按 FIST、QM/MM、半经验方法、响应与激发态分别建立匹配算例。记录力场参数、分区、耦合方式和输出单位，逐项验收。 |
| 5 | 其余顶层模块与组合 | 按固定版本输入手册清点剩余用户工作流，包括 ATOM、NEGF、重启、多个 FORCE_EVAL 和并行任务。为每项记录 Atomiverse 入口、缺口、依赖、参照输入及验收标准；未映射项保持开放。 |

## 首个交付项：GPW 多重网格的截断能

- 对自动生成的几何级数，零起算第 i 层的截断能为 `CUTOFF / PROGRESSION_FACTOR^i`。比例默认 3，`REL_CUTOFF` 用于按 Gaussian 乘积的指数选层。手动截断能列表及 `COMMENSURATE` 另行验收。[CP2K MGRID](https://manual.cp2k.org/cp2k-2026_2-branch/CP2K_INPUT/FORCE_EVAL/DFT/MGRID.html) · [CP2K 网格收敛教程](https://manual.cp2k.org/cp2k-2026_2-branch/methods/dft/cutoff.html)
- 定向单元验收：324 Ry、四层、默认比例应产生 324、108、36、12 Ry。320 Ry、三层、比例 2.5 应产生 320、128、51.2 Ry。覆盖单层和无效比例。
- 科学验收：通过现有周期性 GPW 基准把同一输入中的网格控制传给两个程序。先比较 H₂，再比较带 k 点的 Si₄ 和自旋极化 H₃。H₂ 分别使用显式比例 2 和默认比例 3，在相同的 384 Ry 截断能与 96 Ry 相对截断能下比较。保留现有阈值：能量 5×10⁻⁶ Ha、每个力分量 5×10⁻⁵ Ha/Bohr、三个对角应力分量 5×10⁻⁵ Ha/Bohr³。[基准输入、命令与阈值](benchmarks/periodic/README.md)

## 如何关闭一个功能缺口

在对应路线图记录 CP2K 版本、原始输入、单位和符号、Atomiverse 调用、适用后端、实测误差与证据位置。原语用单元测试验证；完整求解在科学基准中运行，区分 CPU 和 CUDA 实测。对高成本方法先验证小体系，再进行规模与性能比较。只有实际覆盖的设置和可观测量可以标记为已对齐。
