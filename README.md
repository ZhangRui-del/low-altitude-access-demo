# 低空起降场选址与路径接驳联合优化 Demo v0.1

## 项目目标

本项目构建一个轻量、可运行、可展示的低空起降场选址与地面接驳分配 Demo。流程包括模拟需求点生成、候选起降场生成、三类启发式选址、需求点到最近起降场分配、指标评价和图片输出。

本 Demo 只使用可复现的模拟数据，不接入正式论文实验项目，不使用深度学习、GNN、DRL 或强化学习训练。

注意：本项目使用模拟数据，不包含正式论文数据；上传 GitHub 或发送审查材料时不要上传 `.venv`。

## 与运筹优化、路径接驳、低空起降场选址的关系

低空起降场选址可以抽象为设施选址问题：在候选点集合中选择有限数量的设施，使需求覆盖、接驳距离、服务冗余和空间布局达到较优平衡。路径接驳在本 Demo 中被简化为需求点到最近已选起降场的欧氏距离分配，用于快速展示“选址结果如何影响地面接驳成本”。

三个方法覆盖了从简单打分到空间约束再到轻量图感知的递进关系：

- `score_top_k`：按候选点基础得分直接选择前 K 个点。
- `spatial_diversity_greedy`：在基础得分之外加入空间分散度，降低点位过度聚集。
- `graph_aware_greedy`：结合候选点邻近关系和需求覆盖边际收益，减少相邻候选点的重复服务。

## 项目结构

```text
low_altitude_access_demo/
  README.md
  requirements.txt
  src/
    generate_demo_data.py
    site_selectors.py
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
  figures/
    layout_compare.png
    metrics_compare.png
```

## 环境依赖

主要依赖：

- Python 3.10+
- numpy
- pandas
- matplotlib

当前项目已有 `requirements.txt`，可按需安装：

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
- `outputs/selected_sites.csv`：三种方法选出的起降场点位。
- `outputs/assignment.csv`：每个需求点分配到最近已选起降场后的接驳结果。
- `outputs/metrics.csv`：三种选址方法的评价指标。
- `figures/layout_compare.png`：三种方法的空间布局对比图。
- `figures/metrics_compare.png`：三种方法的指标柱状对比图。

## 指标含义

- `coverage_rate`：在覆盖半径内被服务的需求权重占比，越高越好。
- `avg_access_distance`：需求点到最近已选起降场的平均距离，越低越好。
- `weighted_access_cost`：按需求权重加权后的平均接驳距离，越低越好。
- `spatial_dispersion`：已选起降场之间的平均两两距离，越高表示空间分散度越强。
- `service_redundancy`：已覆盖需求点平均可被多少个已选起降场覆盖，用于观察服务重叠。
- `runtime_seconds`：算法运行时间，越低表示计算越轻量。

## 可放入简历的项目描述

构建低空起降场选址与地面接驳联合优化 Demo，使用可复现模拟数据生成需求点与候选点，实现基于得分排序、空间分散贪心和轻量图感知贪心的三类选址策略，并完成需求点最近起降场分配、覆盖率/接驳距离/加权成本/空间分散度/服务冗余等指标评价及可视化对比输出，用于快速展示低空交通基础设施布局方案的建模与评估能力。
