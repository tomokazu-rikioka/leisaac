# トラブルシューティング

エラーメッセージで検索して対処法を見つけてください。

---

## `ModuleNotFoundError: No module named 'pkg_resources'`

flatdict 4.0.1 のビルド時に発生。setuptools 78 以降で `pkg_resources` が除去されたことが原因。

```bash
uv pip install "setuptools<78"
```

インストールコマンドには `--no-build-isolation` を付けること。

---

## `error: Requirement name 'leisaac' matches project name 'leisaac'`

pyproject.toml のプロジェクト名がパッケージ名と衝突している。`leisaac-project` など別の名前に変更する。

---

## `ModuleNotFoundError: No module named 'isaaclab_tasks'`

pip版 `isaaclab` にはこの拡張が含まれない。
セットアップ手順「5. IsaacLab 拡張のソースインストール」を実施すること。

---

## `ModuleNotFoundError: No module named 'omni'`

IsaacSim の Omniverse Kit ランタイムが未初期化。
`SimulationApp` を先に起動してから他のモジュールをインポートする必要がある。

```python
from isaacsim import SimulationApp
simulation_app = SimulationApp({"headless": True})
import leisaac  # この順序が必須
```

EnvHub 経由 (`make_env`) の場合は内部で自動処理されるため不要。

---

## `TypeError: Unable to write from unknown dtype, kind=f, size=0`

環境初期化時に exit code 139 (SIGSEGV) でクラッシュする。
numpy 2.x 系が入っていると IsaacSim のカメラセンサー初期化で発生する。

```bash
uv pip install numpy==1.26.0
```

pyproject.toml にも `numpy==1.26.0` を明記してピン留めすること。

参考: [isaac-sim/IsaacLab#3312](https://github.com/isaac-sim/IsaacLab/issues/3312)

---

## `ImportError: DLL load failed while importing _errors`

h5py のバージョンが IsaacSim 同梱の HDF5 ランタイムと不整合。

```bash
uv pip install h5py==3.12.1
```

---

## `uv run` 実行後にクラッシュするようになった

`uv run` は実行前に `uv sync` を自動実行し、`uv pip install` で入れたパッケージのバージョンを上書きする。
特に numpy が 2.x に戻されるとクラッシュの原因になる。

```bash
# NG: uv sync が走り numpy が上書きされる
uv run python scripts/envhub_random_action.py

# OK: .venv の Python を直接使う
.venv/Scripts/python scripts/envhub_random_action.py     # Windows
.venv/bin/python scripts/envhub_random_action.py          # Linux

# OK: --no-sync で sync をスキップ
uv run --no-sync python scripts/envhub_random_action.py
```

---

## `Do you accept the EULA? ... Unable to bootstrap inner kit kernel: EOF`

初回実行時に NVIDIA Omniverse の EULA 同意が必要。
非インタラクティブ環境 (パイプ経由等) では入力できないため、ターミナルで直接実行する:

```bash
.venv/Scripts/python -c "import isaacsim"
# "Do you accept the EULA? (Yes/No):" → Yes を入力
```

---

## `VK_EXT_memory_budget is not supported on this platform`

Vulkan 関連の警告。**動作に影響なし**、無視して問題ない。

---

## `ImportError: cannot import name 'precise_sleep' from 'lerobot.utils.robot_utils'`

lerobot 0.4.1 では `precise_sleep` ではなく `busy_wait` が正しい関数名。
npaka 記事のコードや公式ドキュメントの一部が古い API 名を使用している場合がある。

```python
# NG
from lerobot.utils.robot_utils import precise_sleep

# OK
from lerobot.utils.robot_utils import busy_wait
```

---

## キャリブレーション時に `EOFError: EOF when reading a line`

キャリブレーションは対話入力が必要。パイプ経由やツール経由では実行できない。
ターミナルから直接実行すること:

```bash
.venv/Scripts/lerobot-calibrate --teleop.type=so101_leader --teleop.port=COM4 --teleop.id=leader
```

---

## `omni.syntheticdata.plugin.dll` でクラッシュ (exit code 139)

NVIDIA ドライバが新しすぎると Isaac Sim 5.1 のカメラレンダリングパイプラインでセグメンテーションフォルトが発生する。
595.x 系で発生を確認。

```
[Fatal] [carb.crashreporter-breakpad.plugin] 000: omni.syntheticdata.plugin.dll!+0x44513
```

**対処:** ドライバを 572.x 系にダウングレードする。

- https://www.nvidia.com/download/index.aspx から Studio Driver 572.83 等を選択
- ヘッドレスモード (`--headless`) でも同様にクラッシュする (Vulkan で `rtx driver verification failed`)

---

## `FileExistsError` (LeRobot データセットキャッシュ)

`collect_pick_orange.py` を `--use_lerobot_recorder` で実行した際、前回の不完全なキャッシュが残っていると発生する。

```
FileExistsError: [WinError 183] ...: 'C:\Users\<user>\.cache\huggingface\lerobot\<repo_id>'
```

**対処:** キャッシュを削除して再実行する。

```bash
rm -rf ~/.cache/huggingface/lerobot/<repo_id>
```

または `--resume` フラグを付けて既存データセットに追記する。

---

## `TypeError: LeRobotDataset.save_episode() got an unexpected keyword argument 'parallel_encoding'`

leisaac 0.3.0 が `save_episode(parallel_encoding=False)` を呼ぶが、lerobot 0.4.1 ではこの引数が存在しない。

**対処:** `.venv/Lib/site-packages/leisaac/enhance/datasets/lerobot_dataset_handler.py` の 79行目を修正する。

```python
# NG
self._lerobot_dataset.save_episode(parallel_encoding=False)

# OK
self._lerobot_dataset.save_episode()
```

---

## シリアルポートが見つからない

SO101 Leader が認識されない場合:

```bash
.venv/Scripts/python -m serial.tools.list_ports
```

- ポートが表示されない場合は USB ケーブルを確認
- Windows のデバイスマネージャー「ポート (COM と LPT)」でも確認可能
- `scripts/envhub_teleop_example.py` 内の `port=` を実際のポート名に変更すること
