# 六通道液冷板稳态热点

[04-cold-plate.npz](04-cold-plate.npz) 为 Solver 独立计算的有限元可视化数据。以下计时来自生成这组数据时的 Solver 测试，不能用于衡量 Atomiverse 的性能。

板顶六个器件合计发热 630 W。第四通道换热减弱时，第五个器件最热，峰值约 51.6943 °C，位置在 (61, 57, 16) mm。

- `points` 为 131,043 个节点坐标，单位 mm。`cells` 为 107,520 个 Hex8 单元。`temperature_C` 是一维节点温度数组。从 +Z 看热点，在 z = 8 mm 处切片观察通道。孔内没有流体网格。
- `source_bounds_mm` 每行依次为一个器件面的 x 下限、x 上限、y 下限、y 上限、z 坐标。`source_power_W` 为器件发热功率。
- `channel_y_mm` 为六条方形通道的中心 y 坐标。通道沿 x 方向贯穿，中心 z = 8 mm，截面为 8 × 8 mm。`channel_power_W` 为各通道带走的热量率。此题仅有一帧稳态固体温度场。

## 原始计算记录

全节点温度和工程表的三轮中位数为 Solver 0.755 s、最快合格的 FeenoX 1.3 块 Jacobi CG 配置 1.946 s，耗时比 **2.578 倍**。可视化导出另计。

## 用 NumPy 读取

数据文件由 Git LFS 管理。使用 Git 克隆后可运行 `git lfs pull --include="examples/fea/04-cold-plate/04-cold-plate.npz"`。以下示例在本算例目录中运行。节点编号从 0 开始，`cells` 按 VTK 顶点次序保存连接关系。

```python
import numpy as np

with np.load("04-cold-plate.npz", allow_pickle=False) as d:
    print(d["points"].shape, d["cells"].shape)
    i = np.argmax(d["temperature_C"])
    print(d["points"][i], d["temperature_C"][i], d["source_power_W"].sum())
```
