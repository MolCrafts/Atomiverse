# 受压钢板六阶屈曲

[02-plate-buckling.npz](02-plate-buckling.npz) 为 Solver 独立计算的有限元可视化数据。以下计时来自生成这组数据时的 Solver 测试，不能用于衡量 Atomiverse 的性能。

1000 × 500 × 5 mm 钢板两端受压。首阶临界压应力为 75.77154 MPa，对应单端约 189.429 kN。首阶沿长度方向有两个方向相反的半波。

- `points` 为 6,435 个节点坐标，单位 mm。`cells` 为 4,096 个 Hex8 单元。
- `mode` 为 1 至 6 阶。`buckling_mode` 形状为 (6, 6435, 3)，表示归一化振型。`critical_stress_MPa`、`critical_end_force_N` 分别是各阶临界压应力幅值和单端临界载荷。
- 选择 `buckling_mode` 的 Z 分量着色，用 Warp By Vector 放大 10–20 倍观察。六阶为独立特征向量，播放时请标注阶次。归一化振幅不代表实际挠度。

## 原始计算记录

预载与六阶屈曲三轮中位数为 Solver 5.543 s、最快合格的 CalculiX 2.24 C3D20R / SPOOLES / NCV 12 配置 14.668 s，耗时比 **2.646 倍**。双方实体离散不同。

## 用 NumPy 读取

数据文件由 Git LFS 管理。使用 Git 克隆后可运行 `git lfs pull --include="examples/fea/02-plate-buckling/02-plate-buckling.npz"`。以下示例在本算例目录中运行。节点编号从 0 开始，`cells` 按 VTK 顶点次序保存连接关系。

```python
import numpy as np

with np.load("02-plate-buckling.npz", allow_pickle=False) as d:
    print(d["points"].shape, d["cells"].shape)
    xyz = d["points"] + 15 * d["buckling_mode"][0]
    print(xyz.shape, d["critical_stress_MPa"][0], d["critical_end_force_N"][0])
```
