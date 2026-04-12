# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## プロジェクト概要

LeIsaac（LeRobot × Isaac Sim/Lab）を使ったロボット操作シミュレーション環境。
テレオペレーション、データ収集、データセット変換、ポリシー学習を行う。

- **Isaac Sim 5.1.0.0** / **Isaac Lab 0.47.2** / **LeRobot 0.4.1** / **leisaac 0.3.0**
- Python 3.11 / PyTorch 2.7.0 (CUDA 12.8) / numpy 1.26.0

## スクリプト実行方法

**重要: `uv run` は使わない。** `uv sync` が依存関係を上書きし、手動でピン留めしたバージョンが壊れる。

```bash
# 正しい実行方法
.venv/Scripts/python scripts/collect_pick_orange.py    # Windows
.venv/bin/python scripts/collect_pick_orange.py         # Linux

# どうしても uv run を使う場合
uv run --no-sync python scripts/collect_pick_orange.py
```

## 依存関係管理

パッケージマネージャは **uv**。基本コマンド:
```bash
uv sync                              # 基本依存のインストール
uv pip install "setuptools<78"       # flatdict ビルド用（78以上は不可）
uv pip install numpy==1.26.0         # numpy 2.x は IsaacSim がクラッシュする
uv pip install h5py==3.12.1          # IsaacSim の HDF5 バージョンに合わせる
```

## アーキテクチャ

### リポジトリ構成
- `scripts/` — ローカル実行スクリプト（データ収集・テレオペ）
- `docs/` — セットアップガイド・トラブルシューティング（日本語）
- `upstream-leisaac/` — 公式 LeIsaac リポジトリ（git submodule）
  - `source/leisaac/leisaac/` — LeIsaac パッケージ本体
  - `dependencies/IsaacLab/` — Isaac Lab ソース

### タスクシステム（`upstream-leisaac/source/leisaac/leisaac/tasks/`）
6つの操作タスク: PickOrange, LiftCube, CleanToyTable, FoldCloth, AssembleHamburger, CleanupTrash。
各タスクは `*_env_cfg.py` でシーン・観測・報酬・ドメインランダマイゼーションを定義。

### データパイプライン
1. **収集** — ステートマシン自動生成 or SO101 Leader によるテレオペ
2. **保存形式** — HDF5（Isaac Lab標準）/ LeRobot Dataset（HuggingFace）
3. **学習** — GR00T / LeRobot policies / OpenPI

### IsaacSim インポート順序
```python
from isaacsim import SimulationApp
simulation_app = SimulationApp({"headless": True})  # 必ず最初に実行
# その後に leisaac 等をインポート
import leisaac
```
SimulationApp が Omniverse Kit ランタイムを初期化するため、この順序は厳守。

## 主要スクリプト

| スクリプト | 用途 |
|-----------|------|
| `scripts/collect_pick_orange.py` | ステートマシンによる自動データ収集（`--num_demos`, `--cameras`, `--use_lerobot_recorder`） |
| `scripts/teleop_pick_orange.py` | SO101 Leader によるテレオペデータ収集（N=成功, R=リセット） |
| `scripts/envhub_random_action.py` | 環境セットアップの動作確認 |
| `scripts/envhub_teleop_example.py` | HuggingFace EnvHub 経由のテレオペ |

## コード規約（upstream-leisaac 準拠）

- **black** フォーマッタ（行長120）
- **isort**（black プロファイル）
- **flake8**（行長120、Google スタイル docstring）
- pre-commit: `cd upstream-leisaac && pre-commit run --all-files`

## 既知の制約

- NVIDIA ドライバは 570.86〜572.x を使用（595.x 以降は `omni.syntheticdata` がクラッシュ）
- numpy は 1.26.0 固定（2.x は IsaacSim と非互換、TypeError: Unknown dtype で即死）
- setuptools は 78 未満（78 以上で flatdict のビルドが失敗）
- `uv run` 後に依存が壊れた場合 → `uv pip install numpy==1.26.0 h5py==3.12.1` で復旧
- LeRobot キャッシュエラー → `rm -rf ~/.cache/huggingface/lerobot/<repo_id>` または `--resume`
