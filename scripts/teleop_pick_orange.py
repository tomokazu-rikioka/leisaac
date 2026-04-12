"""PickOrangeタスクのテレオペレーションデータ収集スクリプト.

SO-ARM100 (SO101) リーダーアームによる手動操作でデータを収集し、HDF5形式で保存します。
LeRobotデータセット形式への直接保存にも対応しています。

操作方法:
    SO101リーダーアームを動かしてフォロワーアームを操作します。
    エピソード管理はキーボードで行います:
        N: 現在のエピソードを成功として終了
        R: 現在のエピソードを失敗としてリセット

使用例:
    # テレオペ プレビュー (録画なし)
    python scripts/teleop_pick_orange.py --port COM3

    # 20エピソードをHDF5で収集
    python scripts/teleop_pick_orange.py --port COM3 --record --num_demos 20

    # LeRobotデータセット形式で保存
    python scripts/teleop_pick_orange.py --port COM3 --record --num_demos 20 \
        --use_lerobot_recorder --lerobot_dataset_repo_id user/pick_orange_dataset

    # カメラ選択: wristカメラのみ
    python scripts/teleop_pick_orange.py --port COM3 --record --num_demos 20 --cameras wrist

    # キャリブレーション実行
    python scripts/teleop_pick_orange.py --port COM3 --recalibrate

    # 既存データセットへの追加
    python scripts/teleop_pick_orange.py --port COM3 --record --num_demos 20 --resume \
        --dataset_file ./datasets/pick_orange/pick_orange_teleop.hdf5
"""

import multiprocessing

if multiprocessing.get_start_method() != "spawn":
    multiprocessing.set_start_method("spawn", force=True)

import argparse
import time

from isaaclab.app import AppLauncher

# ---------------------------------------------------------------------------
# CLI arguments
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(
    description="PickOrangeタスクのテレオペレーションデータ収集",
    formatter_class=argparse.RawDescriptionHelpFormatter,
    epilog="""
エピソード管理:
  N: 現在のエピソードを成功として終了
  R: 現在のエピソードを失敗としてリセット

カメラ選択:
  wrist   グリッパー搭載の手首カメラ (640x480, 75deg FOV)
  front   ロボットベースの正面カメラ (640x480, 78deg FOV)
""",
)
parser.add_argument("--num_envs", type=int, default=1, help="並列環境数 (default: 1)")
parser.add_argument("--port", type=str, default="COM3", help="SO101リーダーアームのシリアルポート (default: COM3)")
parser.add_argument("--recalibrate", action="store_true", help="SO101リーダーアームのキャリブレーション")
parser.add_argument("--seed", type=int, default=None, help="乱数シード")
parser.add_argument(
    "--cameras",
    nargs="+",
    choices=["wrist", "front"],
    default=["wrist", "front"],
    help="使用するカメラ (default: wrist front)",
)
parser.add_argument("--step_hz", type=int, default=60, help="シミュレーションのステップレート Hz (default: 60)")
parser.add_argument("--record", action="store_true", help="データ収集を有効にする")
parser.add_argument("--num_demos", type=int, default=0, help="収集するデモ数 (default: 0=無限)")
parser.add_argument(
    "--dataset_file",
    type=str,
    default="./datasets/pick_orange/pick_orange_teleop.hdf5",
    help="出力ファイルパス (default: ./datasets/pick_orange/pick_orange_teleop.hdf5)",
)
parser.add_argument("--resume", action="store_true", help="既存データセットに追記")
parser.add_argument("--quality", action="store_true", help="高品質レンダリングモード")
parser.add_argument("--use_lerobot_recorder", action="store_true", help="LeRobotデータセット形式で保存")
parser.add_argument("--lerobot_dataset_repo_id", type=str, default=None, help="LeRobotデータセットのリポジトリID")
parser.add_argument("--lerobot_dataset_fps", type=int, default=30, help="LeRobotデータセットのFPS (default: 30)")

AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# --enable_cameras is required for camera data collection
args_cli.enable_cameras = True

app_launcher = AppLauncher(vars(args_cli))
simulation_app = app_launcher.app

# ---------------------------------------------------------------------------
# Post-launch imports (Isaac Sim must be initialized first)
# ---------------------------------------------------------------------------
import gymnasium as gym

import leisaac.tasks  # noqa: F401 -- register environments
import torch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import TerminationTermCfg
from isaaclab_tasks.utils import parse_env_cfg
from leisaac.utils.env_utils import dynamic_reset_gripper_effort_limit_sim

from _helpers import (
    InterruptHandler,
    RateLimiter,
    configure_recording,
    disable_camera,
    disable_camera_observation,
    disable_gravity_on_robot,
    mark_episode_status,
    setup_recorder,
)

TASK_NAME = "LeIsaac-SO101-PickOrange-v0"


# ---------------------------------------------------------------------------
# Environment configuration
# ---------------------------------------------------------------------------


def configure_env(args):
    """Build and configure the environment cfg based on CLI arguments."""
    env_cfg = parse_env_cfg(TASK_NAME, device=args.device, num_envs=args.num_envs)
    env_cfg.use_teleop_device("so101leader")
    env_cfg.seed = args.seed if args.seed is not None else int(time.time())

    if args.quality:
        env_cfg.sim.render.antialiasing_mode = "FXAA"
        env_cfg.sim.render.rendering_mode = "quality"

    # --- Camera selection ---
    all_cameras = {"wrist", "front"}
    disabled_cameras = all_cameras - set(args.cameras)
    for cam in disabled_cameras:
        disable_camera(env_cfg.scene, cam)
        disable_camera_observation(env_cfg.observations, cam)
    print(f"[INFO] Active cameras: {args.cameras}")

    # --- Termination ---
    if hasattr(env_cfg.terminations, "time_out"):
        env_cfg.terminations.time_out = None
    if hasattr(env_cfg.terminations, "success"):
        env_cfg.terminations.success = None

    # --- Recording ---
    if args.record:
        configure_recording(
            env_cfg,
            dataset_file=args.dataset_file,
            resume=args.resume,
            use_lerobot_recorder=args.use_lerobot_recorder,
        )

        if not hasattr(env_cfg.terminations, "success"):
            setattr(env_cfg.terminations, "success", None)
        env_cfg.terminations.success = TerminationTermCfg(
            func=lambda env: torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        )
    else:
        env_cfg.recorders = None

    return env_cfg


def create_teleop_interface(env, args):
    """Create the SO101 leader arm teleoperation interface."""
    from leisaac.devices import SO101Leader

    return SO101Leader(env, port=args.port, recalibrate=args.recalibrate)


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------


def main():
    print("=" * 60)
    print("  PickOrange Teleoperation Data Collection")
    print("=" * 60)
    print(f"  Device  : SO101 Leader ({args_cli.port})")
    print(f"  Cameras : {args_cli.cameras}")
    print(f"  Record  : {args_cli.record}")
    if args_cli.record:
        print(f"  Demos   : {args_cli.num_demos} ({'infinite' if args_cli.num_demos == 0 else 'episodes'})")
        print(f"  Output  : {args_cli.dataset_file}")
        print(f"  Format  : {'LeRobot' if args_cli.use_lerobot_recorder else 'HDF5'}")
        print(f"  Resume  : {args_cli.resume}")
    print("=" * 60)

    env_cfg = configure_env(args_cli)
    env: ManagerBasedRLEnv = gym.make(TASK_NAME, cfg=env_cfg).unwrapped

    # Disable gravity on robot links
    import omni.usd

    stage = omni.usd.get_context().get_stage()
    disable_gravity_on_robot(stage)

    if args_cli.record:
        setup_recorder(
            env, env_cfg,
            use_lerobot_recorder=args_cli.use_lerobot_recorder,
            lerobot_repo_id=args_cli.lerobot_dataset_repo_id,
            lerobot_fps=args_cli.lerobot_dataset_fps,
        )

    teleop_interface = create_teleop_interface(env, args_cli)

    # Teleop key callbacks for episode management
    should_reset_recording_instance = False

    def reset_recording_instance():
        nonlocal should_reset_recording_instance
        should_reset_recording_instance = True

    should_reset_task_success = False

    def reset_task_success():
        nonlocal should_reset_task_success
        should_reset_task_success = True
        reset_recording_instance()

    teleop_interface.add_callback("R", reset_recording_instance)
    teleop_interface.add_callback("N", reset_task_success)
    teleop_interface.display_controls()

    rate_limiter = RateLimiter(args_cli.step_hz)

    if hasattr(env, "initialize"):
        env.initialize()

    # Temporarily disable recorder during initial reset to avoid empty episode export
    _recorder = None
    if args_cli.record and hasattr(env, "recorder_manager"):
        _recorder = env.recorder_manager
        env.recorder_manager = type("Noop", (), {
            "record_pre_reset": lambda *a, **kw: None,
            "record_post_reset": lambda *a, **kw: None,
            "reset": lambda *a, **kw: {},
        })()
    env.reset()
    if _recorder is not None:
        env.recorder_manager = _recorder
    teleop_interface.reset()

    # Resume tracking
    resume_count = 0
    if args_cli.record and args_cli.resume:
        handler = env.recorder_manager._dataset_file_handler
        if hasattr(handler, "_lerobot_dataset") and handler._lerobot_dataset is not None:
            resume_count = handler._lerobot_dataset.meta.total_episodes
        elif hasattr(handler, "get_num_episodes"):
            try:
                resume_count = handler.get_num_episodes()
            except NotImplementedError:
                pass
        print(f"[INFO] Resuming from existing dataset with {resume_count} episodes.")
    recorded_count = resume_count

    recording_active = False
    handler = InterruptHandler()

    try:
        while simulation_app.is_running() and not simulation_app.is_exiting() and not handler.interrupted:
            with torch.inference_mode():
                if env.cfg.dynamic_reset_gripper_effort_limit:
                    dynamic_reset_gripper_effort_limit_sim(env, "so101leader")

                actions = teleop_interface.advance()

                # --- Success: N key pressed ---
                if should_reset_task_success:
                    print("[Episode] SUCCESS")
                    should_reset_task_success = False
                    if args_cli.record:
                        mark_episode_status(env, True)

                # --- Reset: R key pressed or after success ---
                if should_reset_recording_instance:
                    if not recording_active and args_cli.record and hasattr(env, "recorder_manager"):
                        # No frames recorded yet — skip recorder during reset to avoid empty episode error
                        _rec = env.recorder_manager
                        env.recorder_manager = type("Noop", (), {
                            "record_pre_reset": lambda *a, **kw: None,
                            "record_post_reset": lambda *a, **kw: None,
                            "reset": lambda *a, **kw: {},
                        })()
                        env.reset()
                        env.recorder_manager = _rec
                    else:
                        env.reset()
                    should_reset_recording_instance = False
                    if recording_active:
                        if args_cli.record:
                            print("[Recording] Stopped")
                        recording_active = False
                    if args_cli.record:
                        mark_episode_status(env, False)

                    # Update demo count
                    if args_cli.record:
                        actual = env.recorder_manager.exported_successful_episode_count + resume_count
                        if actual > recorded_count:
                            recorded_count = actual
                        print(f"[Progress] {recorded_count}/{args_cli.num_demos} demos recorded")

                    # Check completion
                    if (
                        args_cli.record
                        and args_cli.num_demos > 0
                        and recorded_count >= args_cli.num_demos
                    ):
                        print(f"\n[DONE] All {args_cli.num_demos} demos collected!")
                        break

                elif actions is None:
                    env.render()

                # --- Normal step ---
                else:
                    if not recording_active:
                        if args_cli.record:
                            print("[Recording] Started")
                        recording_active = True
                    env.step(actions)

                rate_limiter.sleep(env)

            if handler.interrupted:
                break

    except Exception as e:
        import traceback

        print(f"\n[ERROR] {e}")
        traceback.print_exc()
    finally:
        handler.restore()
        if args_cli.record and hasattr(env.recorder_manager, "finalize"):
            env.recorder_manager.finalize()
        env.close()
        simulation_app.close()

    if args_cli.record:
        print(f"\n[Summary] Recorded {recorded_count} episodes -> {args_cli.dataset_file}")


if __name__ == "__main__":
    main()
