# LeIsaac 機能まとめ

## 1. LeIsaacとは

LeIsaac は [Lightwheel AI](https://github.com/LightwheelAI/leisaac) が開発するオープンソースフレームワークで、**LeRobot**（Hugging Face のロボティクスフレームワーク）と **Isaac Sim / Isaac Lab**（NVIDIA の物理シミュレーション基盤）を接続する。

主な機能:
- シミュレーション内でのテレオペレーション（遠隔操作）
- データ収集・データセット変換
- 模倣学習ポリシーの学習・推論

### アーキテクチャ

```
LeIsaac
├── Tasks       … マニピュレーション環境（タスク定義）
├── Assets      … ロボット・シーン・オブジェクトのアセット
├── Devices     … テレオペレーション用コントローラ
├── Datagen     … ステートマシンによる自動データ生成
├── Enhance     … 拡張機能（布オブジェクト、Digital Twin、レコーダ）
├── Policy      … ポリシー推論（GR00T, LeRobot, OpenPI）
├── Utils       … ドメインランダマイゼーション、ヘルパー
└── Scripts     … テレオペ、データセット変換、リプレイ等
```

### 動作要件

| 項目 | 要件 |
|------|------|
| Isaac Sim | 5.1.0.0 |
| Isaac Lab | 0.47.2 |
| LeRobot | 0.4.1 |
| Python | 3.11+ |
| GPU | NVIDIA RTX シリーズ (VRAM 12GB以上推奨) |

---

## 2. 対応ロボット

| ロボット | 構成 | 用途 |
|----------|------|------|
| SO101 Follower (単腕) | 6自由度アーム + グリッパ | テーブル上のマニピュレーション |
| SO101 Follower (双腕) | 2台のSO101で左右アーム構成 | 両手協調作業 |
| LeKiwi | 移動台車 + 単腕 | 移動マニピュレーション |

---

## 3. 対応タスク・シーン

### タスク一覧

| タスク | 環境ID | 説明 |
|--------|--------|------|
| Pick Orange | `LeIsaac-SO101-PickOrange-v0` | オレンジ3個を皿に載せる |
| Lift Cube | `LeIsaac-SO101-LiftCube-v0` | 赤いキューブを持ち上げる |
| Clean Toy Table | `LeIsaac-SO101-CleanToyTable-v0` | 文字ブロックを箱に入れる |
| Fold Cloth | `LeIsaac-SO101-FoldCloth-BiArm-v0` | 布を折りたたむ（双腕） |
| Assemble Hamburger | `LeIsaac-SO101-AssembleHamburger-v0` | ハンバーガーを組み立てる |
| Cleanup Trash | `LeIsaac-LeKiwi-CleanupTrash-v0` | 床のゴミを拾う（移動ロボット） |

各タスクに通常版と Direct 版（`-Direct`）が存在する。

### シーン一覧

| シーン | 用途 |
|--------|------|
| Kitchen | PickOrange, AssembleHamburger |
| Simple | LiftCube |
| Bedroom | CleanToyTable等 |
| Loft | CleanupTrash等 |
| Toyroom | CleanToyTable等 |

---

## 4. データ収集機能

### 4.1 テレオペレーション

人間がリーダーデバイスを操作し、シミュレーション内のロボットを動かしてデータを収集する。

| リーダーデバイス | 説明 |
|------------------|------|
| SO101 Leader アーム | 実機ハードウェアで直接操作 |
| キーボード | SE3空間での操作 |
| ゲームパッド | コントローラ操作 |

収集データ:
- 関節位置・速度・トルク
- カメラ画像 (RGB, 640x480, 30FPS)
- グリッパ状態
- エンドエフェクタのフレーム・変換
- アクション（関節目標値、グリッパコマンド）
- エピソードメタデータ（成功/失敗、長さ等）

スクリプト: `scripts/environments/teleoperation/teleop_se3_agent.py`

### 4.2 ステートマシンによる自動データ生成

人手なしでスクリプト化されたポリシーがタスクを自動実行し、データを生成する。

- 対応タスク: PickOrange, AssembleHamburger, FoldCloth, CleanToyTable, CleanupTrash
- 高速生成 (60Hz以上)
- 成功したエピソードのみ自動フィルタリング
- `num_demos` で生成エピソード数を指定可能

スクリプト: `scripts/datagen/state_machine/generate.py`

### 4.3 データセット形式と変換

| 形式 | 説明 |
|------|------|
| HDF5 | Isaac Lab標準。gzip/lzf圧縮対応 |
| LeRobot Dataset | HuggingFace Hub対応。テレオペ中に直接記録も可能 |

変換スクリプト:
- `scripts/convert/isaaclab2lerobot.py` (Isaac Lab → LeRobot)
- `scripts/convert/lerobot2isaaclab.py` (LeRobot → Isaac Lab)

---

## 5. ドメインランダマイゼーション（環境条件変更）

LeIsaac はシミュレーション環境の条件をエピソードリセットごとに変更できる。これにより、同一タスクを異なる環境条件で実行したデータセットを取得可能。

### 5.1 カメラ位置・角度の変更

**対応状況: LeIsaac標準機能で対応済み**

`randomize_camera_uniform()` 関数でカメラの位置 (x, y, z) と回転 (roll, pitch, yaw) をランダマイズできる。

```python
# 例: PickOrangeタスクでの設定
randomize_camera_uniform(
    "front",
    pose_range={
        "x": (-0.025, 0.025),     # +/-2.5cm
        "y": (-0.025, 0.025),
        "z": (-0.025, 0.025),
        "roll": (-0.0436, 0.0436),  # +/-2.5度
        "pitch": (-0.0436, 0.0436),
        "yaw": (-0.0436, 0.0436),
    },
    convention="ros",
)
```

ソースコード: `source/leisaac/leisaac/utils/domain_randomization.py`

### 5.2 オブジェクト位置の変更

**対応状況: LeIsaac標準機能で対応済み**

`randomize_object_uniform()` でリジッドボディの位置・回転をランダマイズ。

```python
# 例: オレンジの位置を +/-3cm でランダマイズ
randomize_object_uniform(
    "Orange001",
    pose_range={"x": (-0.03, 0.03), "y": (-0.03, 0.03), "z": (0.0, 0.0)}
)
```

布などの変形可能オブジェクトには `randomize_particle_object_uniform()` を使用する。

### 5.3 照度・ライティングの変更

**対応状況: 基本設定は可能。詳細制御にはIsaac Lab APIの直接利用が必要**

- Dome Light の色 (RGB) と強度 (intensity) はシーン設定で調整可能
- デフォルト: 色 `(0.75, 0.75, 0.75)`, 強度 `1000〜3000`
- エピソードごとのランダマイズにはイベントターム (`EventTermCfg`) を拡張実装する必要がある
- Isaac Lab の Replicator API を使えば、より詳細な照明条件（スポットライト追加、影の制御等）が可能

### 5.4 テクスチャ・背景の変更

**対応状況: Digital Twin機能で背景合成が可能。Cosmos連携で視覚拡張も可能**

- **Digital Twin 環境** (`ManagerBasedRLDigitalTwinEnvCfg`): セマンティックセグメンテーションで前景（ロボット・物体）を保持しつつ、背景を実世界画像に差し替える
  - モード: none / debug (50:50ブレンド) / background (完全置換)
  - Sim2Real 転移に有効（SIMPLER, ManiSkill にインスパイア）
- **NVIDIA Cosmos Transfer1 連携**: デモンストレーション動画に対して照明・テクスチャ・背景を多様化する視覚拡張が可能

### 5.5 物理パラメータの変更

**対応状況: Isaac Lab APIを直接使用して対応可能**

- 摩擦係数、質量、ダンピング等の変更が可能
- 重力の無効化: `disable_rigid_body_gravity()` 関数あり

### 対応状況サマリ

| 環境条件 | LeIsaac標準 | 拡張実装要 | 備考 |
|----------|:-----------:|:----------:|------|
| カメラ位置・角度 | ○ | | `randomize_camera_uniform` |
| オブジェクト位置 | ○ | | `randomize_object_uniform` |
| 照度・ライティング | △ | ○ | Dome Light基本設定は可。詳細制御は要拡張 |
| テクスチャ・背景 | △ | ○ | Digital Twin機能あり。Replicator APIで詳細制御 |
| 物理パラメータ | | ○ | Isaac Lab API直接利用 |

---

## 6. 模倣学習パイプライン

### 6.1 全体フロー

```
データ収集 → データセット変換 → ポリシー学習 → シミュレーション評価 → 実機展開
```

### 6.2 対応ポリシー

| ポリシー | 提供元 | 特徴 |
|----------|--------|------|
| GR00T N1.5 / N1.6 | NVIDIA | ファウンデーションモデル。ZMQリモート推論。言語指示対応 |
| LeRobot ポリシー | Hugging Face | SmolVLA等。gRPCサーバベース |
| OpenPI | Physical Intelligence | WebSocketリモート推論。言語ガイド付き |

### 6.3 学習に必要なデータ量の目安

- GR00T N1.5 の fine-tuning: **約50エピソード**から有効（公式チュートリアルより）
- ステートマシン自動生成を使えば、1条件あたり数分で50〜100エピソードの生成が可能

評価スクリプト: `scripts/evaluation/policy_inference.py`

---

## 7. データ収集の回数・再現性

### 同一条件でのデータ収集は1回で十分か?

**結論: 各環境条件につき1回のデータ収集セッション（十分なエピソード数）で基本的にOK。**

| 収集方法 | 1回で十分な理由 | 推奨エピソード数 |
|----------|----------------|-----------------|
| ステートマシン自動生成 | エピソードごとにオブジェクト位置等にランダム性あり。同一条件でも多様なデータが得られる | 50〜100 |
| テレオペレーション | 人間の操作のばらつきが自然なデータ多様性を生む | 50+ |

### 複数回収集が必要なケース

- **学習結果の分散を評価したい場合**: 同一データセットで複数回学習（シード違い）する方が効率的
- **データ収集自体の再現性を検証したい場合**: 同一条件で複数データセットを生成して比較
- **統計的に厳密な比較が必要な場合**: 条件ごとに3〜5データセット生成 × 各3〜5シードで学習

### 推奨ワークフロー

```
条件A (標準カメラ位置)   → 50エピソード生成 → ポリシー学習 (3シード) → 評価
条件B (カメラ位置変更)   → 50エピソード生成 → ポリシー学習 (3シード) → 評価
条件C (照度変更)         → 50エピソード生成 → ポリシー学習 (3シード) → 評価
...
→ 各条件の成功率を比較し、環境条件が精度に与える影響を分析
```

---

## 8. 環境条件変更による検証の実現可能性

### 結論: 可能

LeIsaac とその基盤である Isaac Lab を組み合わせることで、**同一タスクの同一挙動を異なる環境条件で実行し、それぞれのデータセットを収集して模倣学習の精度変化を検証する**ことは可能である。

### 推奨アプローチ

1. **ベースライン設定**: 標準環境条件でステートマシン自動生成を実行し、ベースラインデータセットを作成
2. **条件変更**: タスク設定ファイル (`*_env_cfg.py`) 内のドメインランダマイゼーション設定を変更
3. **データ生成**: 各条件で同数のエピソードを生成（ステートマシン推奨）
4. **学習**: 各データセットで同一ポリシーを同一ハイパーパラメータで学習（複数シード）
5. **評価**: 標準環境 or 全条件で評価し、成功率を比較

### 注意点

- 照度・テクスチャの変更には `EventTermCfg` の拡張実装が必要
- Isaac Lab の [Augmented Imitation Learning](https://isaac-sim.github.io/IsaacLab/main/source/overview/imitation-learning/augmented_imitation.html) では、視覚変化を加えた学習により成功率が11-25%→62-78%に向上した事例がある
- 既存の `domain_randomization.py` を参考にカスタムランダマイゼーション関数を追加するのが効率的

---

## 9. 参考情報

### コードベース

| モジュール | パス |
|------------|------|
| タスク定義 | `upstream-leisaac/source/leisaac/leisaac/tasks/` |
| ドメインランダマイゼーション | `upstream-leisaac/source/leisaac/leisaac/utils/domain_randomization.py` |
| ステートマシンデータ生成 | `upstream-leisaac/source/leisaac/leisaac/datagen/` |
| Digital Twin | `upstream-leisaac/source/leisaac/leisaac/enhance/envs/` |
| ポリシー推論 | `upstream-leisaac/source/leisaac/leisaac/policy/` |
| データセット変換 | `upstream-leisaac/scripts/convert/` |

### 外部リソース

| リソース | URL |
|----------|-----|
| LeIsaac GitHub | https://github.com/LightwheelAI/leisaac |
| LeIsaac 公式ドキュメント | https://lightwheelai.github.io/leisaac/ |
| HuggingFace LeRobot EnvHub | https://huggingface.co/docs/lerobot/envhub_leisaac |
| Seeed Studio チュートリアル | https://wiki.seeedstudio.com/simulate_soarm101_by_leisaac/ |
| Isaac Lab Augmented Imitation Learning | https://isaac-sim.github.io/IsaacLab/main/source/overview/imitation-learning/augmented_imitation.html |
| NVIDIA Visual Domain Randomization ガイド | https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-lab/latest/transferring-robot-learning-policies-from-simulation-to-reality/03-bridging-the-gap-simulation-enhancement/01-visual-domain-randomization.html |
| SIGGRAPH 2025 セッション | https://www.nvidia.com/en-us/on-demand/session/siggraph25-s11/ |
