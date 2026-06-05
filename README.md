# 低空起降场选址与路径接驳联合优化 Demo v0.2

## 项目目标

本项目构建一个轻量、可运行、可展示的低空起降场选址与地面接驳路径规划 Demo。流程包括模拟需求点生成、候选起降场生成、模拟路网构建、候选点选址、需求点吸附到路网、基于图最短路的接驳距离计算、多组实验评价和可视化输出。

明确声明：本项目使用模拟数据，不包含正式论文数据；不接入正式论文实验项目；不使用深度学习、GNN、DRL 或强化学习训练。上传 GitHub 或发送审查材料时不要上传 `.venv`、`.idea`、`__pycache__` 和 `data/` 下的模拟原始数据。

## v0.2 新增内容

- 新增 `src/road_graph.py`，构建轻量模拟路网图。
- 使用 NetworkX 生成规则网格路网，并对内部节点和边权重加入可复现扰动。
- 将需求点和候选起降场吸附到最近路网节点。
- 使用 Dijkstra 计算需求点到已选起降场的路网最短接驳距离。
- 提供 A* 路径计算支持，启发式函数为节点坐标的欧氏距离。
- 增加 K=8、K=10、K=12 三组实验对比。
- 新增 `outputs/metrics_v0_2.csv` 和 `figures/metrics_v0_2_compare.png`。
- 新增可选路网布局图 `figures/road_graph_layout.png`。

## 与运筹优化、路径规划和低空选址的关系

低空起降场选址可以抽象为设施选址问题：在候选点集合中选择有限数量的设施，使需求覆盖、接驳距离、服务冗余和空间布局达到较优平衡。v0.2 将原先的欧氏距离接驳扩展为图最短路接驳，更接近实际道路网络中的地面接驳路径成本。

三个选址方法体现了从单目标到多因素启发式的递进：

- `score_top_k`：按候选点基础得分直接选择前 K 个点。
- `spatial_diversity_greedy`：在基础得分之外加入空间分散度，降低点位过度聚集。
- `graph_aware_greedy`：结合候选点邻近关系和需求覆盖边际收益，减少相邻候选点的重复服务。

## 模拟路网图构建方法

`build_grid_road_graph(...)` 使用 NetworkX 构建二维网格图：

- 节点包含 `x`、`y` 坐标。
- 默认构建 16 x 16 网格，共 256 个路网节点。
- 相邻网格节点之间建立无向边。
- 边权重基于两端节点欧氏距离，并乘以小幅随机扰动系数，模拟道路绕行或通行成本差异。
- 随机扰动使用固定 seed，保证结果可复现。

## Dijkstra / A* 接驳路径计算说明

`road_graph.py` 提供：

- `snap_points_to_graph(...)`：将需求点和候选点吸附到最近路网节点。
- `compute_shortest_path_distance(...)`：计算单对节点最短路距离，支持 `dijkstra` 和 `astar`。
- `compute_access_distance_matrix(...)`：计算所有需求点到已选起降场的路网距离矩阵。

主流程默认使用 Dijkstra：

```python
SHORTEST_PATH_ALGORITHM = "dijkstra"
```

A* 已实现，启发式函数为路网节点坐标之间的欧氏距离。若要切换为 A*，可在 `src/main.py` 中将 `SHORTEST_PATH_ALGORITHM` 改为 `"astar"`。当前 Demo 默认使用 Dijkstra，是为了保持结果稳定、逻辑直观和运行轻量。

## 多组实验设置

v0.2 默认运行三组实验：

- `experiment_k_8`：每种算法选择 8 个起降场。
- `experiment_k_10`：每种算法选择 10 个起降场，作为主实验输出。
- `experiment_k_12`：每种算法选择 12 个起降场。

每组实验均运行三种算法：

- `score_top_k`
- `spatial_diversity_greedy`
- `graph_aware_greedy`

## 项目结构

```text
low_altitude_access_demo/
  README.md
  requirements.txt
  .gitignore
  src/
    generate_demo_data.py
    site_selectors.py
    road_graph.py
    evaluate.py
    visualize.py
    main.py
  data/
    demand_points.csv
    candidate_sites.csv
  outputs/
    selected_sites.csv
    assignment.csv
    metrics.csv
    metrics_v0_2.csv
  figures/
    layout_compare.png
    metrics_compare.png
    metrics_v0_2_compare.png
    road_graph_layout.png
```

## 环境依赖

主要依赖：

- Python 3.10+
- numpy
- pandas
- matplotlib
- networkx

安装依赖：

```bash
pip install -r requirements.txt
```

## 运行命令

在项目根目录运行：

```bash
python src/main.py
```

## 输出文件说明

- `data/demand_points.csv`：模拟需求点，包含 `id, x, y, weight`。
- `data/candidate_sites.csv`：模拟候选起降场，包含 `id, x, y, base_score`。
- `outputs/selected_sites.csv`：主实验 `experiment_k_10` 下三种方法选出的起降场点位。
- `outputs/assignment.csv`：主实验 `experiment_k_10` 下每个需求点分配到最近已选起降场后的接驳结果。
- `outputs/metrics.csv`：主实验 `experiment_k_10` 的评价指标。
- `outputs/metrics_v0_2.csv`：K=8、K=10、K=12 三组实验的完整评价指标。
- `figures/layout_compare.png`：主实验空间布局对比图。
- `figures/metrics_compare.png`：主实验指标柱状对比图。
- `figures/metrics_v0_2_compare.png`：三组实验多指标对比图。
- `figures/road_graph_layout.png`：模拟路网、需求点、候选点和主实验选中点展示图。

## 指标含义

- `experiment_name`：实验名称，例如 `experiment_k_8`。
- `distance_mode`：接驳距离计算方式，v0.2 主流程为 `graph_shortest_path`。
- `coverage_rate`：在覆盖半径内被服务的需求权重占比，越高越好。
- `avg_access_distance`：需求点到最近已选起降场的平均路网接驳距离，越低越好。
- `weighted_access_cost`：按需求权重加权后的平均路网接驳距离，越低越好。
- `spatial_dispersion`：已选起降场之间的平均两两欧氏距离，越高表示空间分散度越强。
- `service_redundancy`：已覆盖需求点平均可被多少个已选起降场覆盖，用于观察服务重叠。
- `runtime_seconds`：选址和接驳距离矩阵计算总耗时，越低表示计算越轻量。

## 可放入简历的项目描述

构建低空起降场选址与地面接驳路径规划 Demo，基于可复现模拟数据生成需求点、候选点和扰动网格路网，实现得分排序、空间分散贪心和轻量图感知贪心三类选址策略；将需求点和候选点吸附到路网节点，使用 Dijkstra 计算路网最短接驳成本，并完成 K=8/10/12 多组实验下的覆盖率、加权接驳成本、空间分散度、服务冗余和运行时间等多目标指标评价及可视化对比，用于展示运筹优化、路径规划、设施选址和多目标评价能力。
