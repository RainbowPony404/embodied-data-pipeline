# Embodied Data Pipeline

从机器人 MCAP 原始包到 VLA 训练数据集的端到端数据管线。

## 流程

mcap → 解析 → 时间戳对齐 → 质量审计 → 导出训练集/异常报告

## 核心能力

- **MCAP 解析**：读取 `/whole_body/frame`，解码 Base64 图像，提取 48 维关节状态与动作
- **时间戳对齐**：`merge_asof` 最近邻匹配，容差 20ms
- **自动审计**：动态扫描关节，定位最差关节、最差文件、最差帧
- **质量门禁**：时间戳断层剔除、模糊帧剔除、误差阈值分流
- **输出**：`train.jsonl`（训练集）、`bad_report.jsonl`（异常报告）

## 结果

- 647 帧原始数据 → 97 列结构化表
- 训练集 1872 条，异常报告 30 条

## 架构

![architecture](architecture.png)

## 误差可视化

![error](q29_error_plot.png)
