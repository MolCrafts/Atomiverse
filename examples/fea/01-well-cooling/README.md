# 三层井筒冷冲击与套管热应力

[01-well-cooling.npz](01-well-cooling.npz) 为 Solver 独立计算的有限元可视化数据。以下计时来自生成这组数据时的 Solver 测试，不能用于衡量 Atomiverse 的性能。

井壁从 100 °C 骤降到 −20 °C。10 s 时首圈钢单元的环向拉应力约 253.02 MPa。建议先看温度前沿，再用环向应力观察钢套管、水泥环和围岩的材料分界。

- `points` 为 6,450 个节点坐标，单位 m。`cells` 为 3,072 个 Hex8 单元。`material_id` 的 1、2、3 依次代表钢、水泥和围岩。模型是厚 0.1 m 的四分之一圆环。
- `time_100000_s` 和 `temperature_100000_C` 是主序列，321 帧。将键中的 100000 换成 10、100 或 1000，可取各 65 帧的三段早期热历史。四段均从零时刻开始，分开播放。
- `stress_time_s` 给出 13 个静力平衡时刻。`stress_temperature_C` 和 `displacement_m` 为对应节点温度和位移。`radial_MPa`、`hoop_MPa`、`axial_MPa`、`von_Mises_MPa` 均为单元场。可将位移叠加到原始节点坐标，按单元着色以保留材料间应力跳变。

## 原始计算记录

长历史热分析三轮中位数为 Solver 7.457 s、最快合格的 CalculiX 2.24 迭代 Cholesky 30.684 s，耗时比 **4.115 倍**。四段热分析和 13 个结构作业累计 56.742 s，整条链路未作同范围比速。

## 用 NumPy 读取

数据文件由 Git LFS 管理。使用 Git 克隆后可运行 `git lfs pull --include="examples/fea/01-well-cooling/01-well-cooling.npz"`。以下示例在本算例目录中运行。节点编号从 0 开始，`cells` 按 VTK 顶点次序保存连接关系。

```python
import numpy as np

with np.load("01-well-cooling.npz", allow_pickle=False) as d:
    print(d["points"].shape, d["cells"].shape)
    # 第 10 秒的环向应力和长时段最终温度
    j = np.flatnonzero(np.isclose(d["stress_time_s"], 10.0))[0]
    steel = d["material_id"] == 1
    print(d["hoop_MPa"][j, steel].max(), d["temperature_100000_C"][-1].min())
```
