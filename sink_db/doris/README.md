# Doris Sink

将 stage60_merge 输出的 JSON 文件导入 Doris 数据库。

## 前置条件

1. Doris 集群已启动（参考 `docs/doris_install_guide_zh.md`）
2. `speech_data.audio_segments` 表已创建：

```bash
mysql -h <fe_host> -P 9030 -u root < sink_db/doris/schema.sql
```

## 配置

配置文件: `conf/sink_db/doris.yaml`（从 `conf/sink_db/doris.yaml.example` 复制并修改）

加载优先级: 命令行参数 > 环境变量 (`DORIS_SINK_*`) > 配置文件 > 默认值

## 使用

```bash
# 通过 scripts/run_sink.sh（推荐）
bash scripts/run_sink.sh --dataset <数据集名>

# 直接调用
python -m sink_db.doris.run --merge_dir /path/to/stage60_merge

# 指定配置文件
python -m sink_db.doris.run --merge_dir /path/to/stage60_merge --config conf/sink_db/doris_prod.yaml

# 命令行覆盖个别参数
python -m sink_db.doris.run --merge_dir /path/to/stage60_merge --max_workers 8

# 环境变量覆盖（容器化部署）
export DORIS_SINK_FE_HOST=10.0.0.1
python -m sink_db.doris.run --merge_dir /path/to/stage60_merge
```

## 文件说明

| 文件 | 说明 |
|------|------|
| `schema.sql` | Doris 建表 DDL |
| `schema.py` | Python 侧列定义（与 schema.sql 保持一致） |
| `config.py` | 配置加载（yaml + 环境变量 + 命令行） |
| `sink.py` | 核心写入逻辑（Stream Load + 并发遍历） |
| `run.py` | 命令行入口 |
