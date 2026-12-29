# 预压衬板往复剪切与局部微滑

[03-friction-pad.npz](03-friction-pad.npz) 为 Solver 独立计算的有限元可视化数据。以下计时来自生成这组数据时的 Solver 测试，不能用于衡量 Atomiverse 的性能。

两片长 80 mm、各厚 4 mm 的衬板保持压紧并承受反向剪切。首次卸载后中心仍有约 3.118 μm 的相对错位。几何变形后，界面积分点云仍按参考坐标显示。可用半透明显示衬板，在界面上按 `sliding` 或 `slip_mm` 着色。

- `increment` 为 1–109 的准静态步号。数组下标从 0 开始，12、24、36、108 分别为首次正峰值、首次卸载、首次反向峰值和末帧。
- `points` 为 9,826 个独立节点，单位 mm。`cells` 为 9,216 个四边形。`pad_id` 为 0 时属下片，为 1 时属上片。界面两侧保留不同的节点编号，不能按坐标合并。`displacement_mm` 为二维节点位移，导出时补零作为 Z 分量。`von_Mises_MPa` 和 `shear_xy_MPa` 为单元平均应力张量对应的等效应力和物理剪应力。
- `interface_points` 与 `weight_mm` 给出 1,024 个界面积分点的参考坐标及权重。跨步按原编号对应，画沿程曲线可用 `np.argsort(data["interface_points"][:, 0])` 同步排序。
- `jump_mm` 为上片减下片的位移跳量，`slip_mm` 为历史滑移，`slip_step_mm` 为本步增量。`sliding` 按原始滑移增量绝对值大于 1e−10 mm 判定。`pressure_MPa` 压为正，`shear_MPa` 为有符号切向阻力。`dissipation_N_per_mm` 和 `dissipation_step_N_per_mm` 为单位面积累计和本步耗散。
- 作图用 `center_jump_mm` 对 `T_MPa` 绘制滞回环，按步显示 `dissipation_total_Nmm`。中心跳量来自 x = 40 mm 处上下节点。

## 原始计算记录

完整 109 步同核顺序复算中，Solver 120.145 s，CalculiX 2.24 用时 439.294 s，单次耗时比 **3.656 倍**。两端局部历史输出不等价，该比值不参与最快合格开源配置排名。

## 用 NumPy 读取

数据文件由 Git LFS 管理。使用 Git 克隆后可运行 `git lfs pull --include="examples/fea/03-friction-pad/03-friction-pad.npz"`。以下示例在本算例目录中运行。节点编号从 0 开始，`cells` 按 VTK 顶点次序保存连接关系。

```python
import numpy as np

with np.load("03-friction-pad.npz", allow_pickle=False) as d:
    print(d["points"].shape, d["cells"].shape)
    i = 24
    xy = d["points"][:, :2] + d["displacement_mm"][i]
    print(d["increment"][i], d["center_jump_mm"][i] * 1000, xy.shape)
```
