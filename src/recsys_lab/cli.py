"""可重复执行的命令行入口。

Notebook 适合探索，但生产流水线不能依赖某个人按顺序点击单元格。因此 notebook 和 CI
最终都调用这里背后的 Python 模块，保证探索路径与自动化路径使用同一份逻辑。
"""

from __future__ import annotations

import json
from pathlib import Path

import typer

from recsys_lab.config import load_config
from recsys_lab.data.generate import SyntheticCommerceGenerator
from recsys_lab.pipelines.local import run_local_pipeline
from recsys_lab.pipelines.retrieval import run_retrieval_pipeline

app = typer.Typer(no_args_is_help=True, help="Synthetic commerce recommendation system lab")


@app.command()
def generate(
    config: str = typer.Option("configs/local.yaml", help="YAML configuration path"),
) -> None:
    """按照固定随机种子生成可重复的合成源表。

    相同配置必须产生相同数据，否则指标变化时无法区分代码变化与随机波动。
    """
    settings = load_config(config)
    output = Path(settings["output_dir"])
    manifest = SyntheticCommerceGenerator(settings).write(output)
    # 打到标准输出后，CI/调度器可以直接收集结果，不必解析非结构化日志。
    typer.echo(json.dumps(manifest, indent=2))


@app.command()
def pipeline(
    config: str = typer.Option("configs/local.yaml", help="YAML configuration path"),
    regenerate: bool = typer.Option(False, help="Regenerate data before running"),
) -> None:
    """运行样本构造、多目标精排、校准和重排的本地闭环。

    ``regenerate`` 默认关闭，避免每次调模型都重新造数；验证生成逻辑时再显式打开。
    """
    metrics = run_local_pipeline(config, regenerate=regenerate)
    typer.echo(json.dumps(metrics, indent=2))


@app.command("train-retrieval")
def train_retrieval_command(
    config: str = typer.Option("configs/local.yaml", help="YAML configuration path"),
    regenerate: bool = typer.Option(False, help="Regenerate data before training"),
) -> None:
    """训练双塔、导出向量并用精确检索评估 Recall@K。

    该命令单独存在，是为了模拟生产中召回模型独立训练和发布。输出 manifest 会把模型、
    词表和 embedding 绑定在同一版本中，避免 query/item tower 或索引混用。
    """
    manifest = run_retrieval_pipeline(config, regenerate=regenerate)
    typer.echo(json.dumps(manifest, indent=2))


@app.command("train-incremental-retrieval")
def train_incremental_retrieval_command(
    config: str = typer.Option("configs/local.yaml", help="YAML configuration path"),
) -> None:
    """从已发布全量双塔 warm start，混合增量窗口与 replay 后发布候选版本。"""
    from recsys_lab.pipelines.incremental_retrieval import run_incremental_retrieval_pipeline

    manifest = run_incremental_retrieval_pipeline(config)
    typer.echo(json.dumps(manifest, indent=2))


@app.command("replay-stream")
def replay_stream_command(
    config: str = typer.Option("configs/local.yaml", help="YAML configuration path"),
) -> None:
    """按 ingest 顺序回放事件流，验证 watermark、去重、迟到和在线特征。"""
    from recsys_lab.pipelines.streaming import run_streaming_replay

    manifest = run_streaming_replay(config)
    typer.echo(json.dumps(manifest, indent=2))


@app.command("train-deep-ranker")
def train_deep_ranker_command(
    config: str = typer.Option("configs/local.yaml", help="YAML configuration path"),
    regenerate: bool = typer.Option(False, help="Regenerate data before training"),
) -> None:
    """训练 DIN/SIM/DCNv2/PLE/ESMM 精排、校准并执行重排样例。"""
    # 延迟导入保持 ``generate`` 命令在未安装 torch 的基础环境中仍然可用。
    from recsys_lab.pipelines.deep_ranking import run_deep_ranking_pipeline

    manifest = run_deep_ranking_pipeline(config, regenerate=regenerate)
    typer.echo(json.dumps(manifest, indent=2))


@app.command("run-all")
def run_all_command(
    config: str = typer.Option("configs/local.yaml", help="YAML configuration path"),
    regenerate: bool = typer.Option(False, help="Regenerate data before the full DAG"),
) -> None:
    """运行数据、双塔/HNSW、深度精排、校准、重排和联合回放总 DAG。"""
    from recsys_lab.pipelines.full import run_full_pipeline

    summary = run_full_pipeline(config, regenerate=regenerate)
    typer.echo(json.dumps(summary, indent=2))


if __name__ == "__main__":
    app()
