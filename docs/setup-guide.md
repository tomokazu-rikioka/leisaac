# LeIsaac セットアップ手順書

LeIsaac は LeRobot と Isaac Sim / Isaac Lab を接続するロボット研究フレームワーク。

- 公式リポジトリ: https://github.com/LightwheelAI/leisaac
- 公式ドキュメント: https://lightwheelai.github.io/leisaac/

## 前提

| 項目 | 要件 |
|------|------|
| OS | Windows 11 / Linux |
| GPU | NVIDIA RTX シリーズ (VRAM 12GB以上推奨) |
| NVIDIA Driver | 570.86 〜 572.x 推奨 (CUDA 12.8 対応) |
| ツール | uv, git |
| ハードウェア (テレオペ時) | SO101 Leader アーム + USB ケーブル |

> **スクリプト実行時の注意:**
> `uv run` は使わず `.venv/Scripts/python` (Windows) または `.venv/bin/python` (Linux) を使う。
> `uv run` は実行前に `uv sync` を行い、手動インストールしたパッケージを上書きしてしまう。
> どうしても `uv run` を使いたい場合は `uv run --no-sync` とする。

## 環境構築

### 1. NVIDIAドライバーの確認・更新

https://www.nvidia.com/download/index.aspx からドライバーをインストール。
Game Ready / Studio どちらでも可。

> **注意:** ドライバが新しすぎると Isaac Sim 5.1 が `omni.syntheticdata.plugin.dll` でクラッシュ (exit code 139) する場合がある。
> 595.x 系で発生を確認。**572.x 系** (Studio Driver 572.83 等) を推奨。

```bash
nvidia-smi
# "CUDA Version" が 12.8 以上であることを確認
```

### 2. プロジェクト初期化と pyproject.toml の作成

```bash
uv init --python 3.11
```

生成された `pyproject.toml` を以下に置き換える:

```toml
[project]
name = "leisaac-project"
version = "0.1.0"
description = "LeIsaac - LeRobot x Isaac Sim/Lab framework"
readme = "README.md"
requires-python = ">=3.11"
dependencies = [
    "torch==2.7.0",
    "torchvision==0.22.0",
    "numpy==1.26.0",
]

[tool.uv.sources]
torch = { index = "pytorch-cu128" }
torchvision = { index = "pytorch-cu128" }

[[tool.uv.index]]
name = "pytorch-cu128"
url = "https://download.pytorch.org/whl/cu128"
explicit = true

[[tool.uv.index]]
name = "nvidia"
url = "https://pypi.nvidia.com"
```

- プロジェクト名は `leisaac` 以外にすること (パッケージ名と衝突する)
- `numpy==1.26.0` は必ず明記する (2.x系だと IsaacSim がクラッシュする)

### 3. 基本依存のインストール

```bash
uv sync
```

### 4. LeIsaac + IsaacSim のインストール

```bash
# setuptools (flatdict ビルドに必要。78以降は pkg_resources が除去されているため不可)
uv pip install "setuptools<78"

# LeIsaac + IsaacSim + IsaacLab
uv pip install "leisaac[isaaclab] @ git+https://github.com/LightwheelAI/leisaac.git#subdirectory=source/leisaac" \
  --extra-index-url https://pypi.nvidia.com \
  --no-build-isolation
```

### 5. IsaacLab 拡張のソースインストール

pip版 `isaaclab` には `isaaclab_tasks` が含まれないため、ソースからインストールする。

```bash
git clone https://github.com/LightwheelAI/leisaac.git upstream-leisaac --recursive

ISAACLAB_PATH="upstream-leisaac/dependencies/IsaacLab"
uv pip install --no-build-isolation -e "$ISAACLAB_PATH/source/isaaclab"
uv pip install --no-build-isolation -e "$ISAACLAB_PATH/source/isaaclab_assets"
uv pip install --no-build-isolation -e "$ISAACLAB_PATH/source/isaaclab_tasks"
uv pip install --no-build-isolation -e "$ISAACLAB_PATH/source/isaaclab_rl"
```

### 6. lerobot のインストールとバージョン修正

```bash
uv pip install lerobot==0.4.1 --no-build-isolation

# lerobot が numpy と h5py を上書きするため再度固定
uv pip install numpy==1.26.0 h5py==3.12.1
```

### 7. EULA への同意 (初回のみ)

ターミナルから直接実行し、`Yes` を入力する:

```bash
.venv/Scripts/python -c "import isaacsim"   # Windows
.venv/bin/python -c "import isaacsim"        # Linux
```

### 8. 動作確認 (ランダムアクション)

```bash
.venv/Scripts/python scripts/envhub_random_action.py --headless
```

SO101 アームがランダムに動き、シミュレーションが進行すれば環境構築成功。

### 9. アセットの配置

ローカルスクリプト (`collect_pick_orange.py` 等) は `assets/` ディレクトリの USD ファイルを参照する。
`envhub_teleop_example.py` のように HuggingFace Hub 経由で環境を作成するスクリプトはアセットが自動ダウンロードされるが、
`parse_env_cfg` でローカルの設定クラスを使うスクリプトはローカルにアセットが必要。

HuggingFace Hub からダウンロードする:

```bash
huggingface-cli download LightwheelAI/leisaac_env assets --include "assets/**" --local-dir .
```

`assets/scenes/kitchen_with_orange/scene.usd` 等が存在すれば OK。

## データ収集 (ステートマシン自動生成)

ステートマシンによる自動データ収集を行い、LeRobot データセット形式で保存する。

```bash
# 3エピソード収集 (LeRobot形式)
.venv/Scripts/python scripts/collect_pick_orange.py \
  --num_demos 3 \
  --use_lerobot_recorder \
  --lerobot_dataset_repo_id ricky0526/pick_orange_dataset

# カメラ選択 (wristのみ)
.venv/Scripts/python scripts/collect_pick_orange.py \
  --num_demos 50 --cameras wrist

# 既存データセットへの追加
.venv/Scripts/python scripts/collect_pick_orange.py \
  --num_demos 20 --resume \
  --use_lerobot_recorder \
  --lerobot_dataset_repo_id ricky0526/pick_orange_dataset
```

> **再実行時の注意:** 前回の実行が途中で失敗した場合、LeRobot のキャッシュディレクトリが残っていると
> `FileExistsError` になる。`--resume` を付けるか、キャッシュを削除してから再実行する:
> ```bash
> rm -rf ~/.cache/huggingface/lerobot/<repo_id>
> ```

## テレオペレーション

SO101 Leader アームでシミュレーション上の Follower を操作する。

### 1. アームの接続とポート確認

SO101 Leader を USB で PC に接続し、ポートを確認する:

```bash
.venv/Scripts/python -m serial.tools.list_ports   # Windows
ls /dev/ttyACM*                                     # Linux
```

Windows では `COM4` のようなポート名が表示される。

### 2. キャリブレーション (初回のみ)

ターミナルから直接実行する (対話的な入力が必要):

```bash
# Windows (COM4 は自分のポートに置き換える)
.venv/Scripts/lerobot-calibrate --teleop.type=so101_leader --teleop.port=COM4 --teleop.id=leader

# Linux
.venv/bin/lerobot-calibrate --teleop.type=so101_leader --teleop.port=/dev/ttyACM0 --teleop.id=leader
```

「Move leader SO101Leader to the middle of its range of motion and press ENTER」と表示されたら、
アームを可動域の中間位置に動かして Enter を押す。

### 3. テレオペの実行

```bash
.venv/Scripts/python scripts/envhub_teleop_example.py
```

- Leader アームを動かすとシミュレーション上の Follower が追従する
- 終了は `Ctrl+C`
- ポートが `COM4` 以外の場合は `scripts/envhub_teleop_example.py` 内の `port=` を変更する

## ディレクトリ構成

```
leisaac/
├── .venv/                          # Python 3.11 仮想環境
├── assets/                         # USD シーン・ロボットアセット (HuggingFace Hub から取得)
├── upstream-leisaac/               # 公式 LeIsaac リポジトリ (サブモジュール含む)
│   └── dependencies/
│       └── IsaacLab/               # IsaacLab ソース
├── scripts/
│   ├── envhub_random_action.py     # ランダムアクション動作確認
│   ├── envhub_teleop_example.py    # テレオペレーション
│   ├── collect_pick_orange.py      # PickOrange 自動データ収集
│   └── teleop_pick_orange.py       # PickOrange テレオペデータ収集
├── docs/
│   ├── setup-guide.md
│   └── troubleshooting.md
├── pyproject.toml
└── uv.lock
```

## インストールされるバージョン一覧

| パッケージ | バージョン |
|-----------|-----------|
| LeIsaac | 0.3.0 |
| IsaacSim | 5.1.0.0 |
| IsaacLab | 0.47.2 (source) |
| IsaacLab Tasks | 0.11.6 (source) |
| PyTorch | 2.7.0+cu128 |
| lerobot | 0.4.1 |
| numpy | 1.26.0 |
| h5py | 3.12.1 |
