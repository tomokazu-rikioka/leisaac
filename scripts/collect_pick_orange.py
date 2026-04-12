"""PickOrangeタスクのデータ収集スクリプト.

ステートマシンによる自動データ収集を行い、HDF5形式で保存します。
LeRobotデータセット形式への直接保存にも対応しています。

使用例:
    # 基本: 50エピソードを自動収集 (両カメラ)
    python scripts/collect_pick_orange.py --num_demos 50

    # カメラ選択: frontカメラのみ
    python scripts/collect_pick_orange.py --num_demos 50 --cameras front

    # カメラ選択: wristカメラのみ
    python scripts/collect_pick_orange.py --num_demos 50 --cameras wrist

    # 両カメラ明示指定
    python scripts/collect_pick_orange.py --num_demos 50 --cameras wrist front

    # LeRobotデータセット形式で保存
    python scripts/collect_pick_orange.py --num_demos 50 --use_lerobot_recorder \
        --lerobot_dataset_repo_id user/pick_orange_dataset

    # 高品質レンダリング + GPU指定
    python scripts/collect_pick_orange.py --num_demos 100 --quality --device cuda:0

    # 既存データセットへの追加
    python scripts/collect_pick_orange.py --num_demos 20 --resume \
        --dataset_file ./datasets/pick_orange/pick_orange.hdf5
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
    description="PickOrangeタスクのデータ収集 (ステートマシン自動生成)",
    formatter_class=argparse.RawDescriptionHelpFormatter,
    epilog="""
カメラ選択:
  wrist   グリッパー搭載の手首カメラ (640x480, 75° FOV)
  front   ロボットベースの正面カメラ (640x480, 78° FOV)

出力形式:
  デフォルト: HDF5形式 (Isaac Lab native)
  --use_lerobot_recorder: LeRobotデータセット形式
""",
)
parser.add_argument("--num_envs", type=int, default=1, help="並列環境数 (default: 1)")
parser.add_argument("--num_demos", type=int, default=50, help="収集するデモ数 (default: 50, 0=無限)")
parser.add_argument("--seed", type=int, default=None, help="乱数シード")
parser.add_argument(
    "--cameras",
    nargs="+",
    choices=["wrist", "front"],
    default=["wrist", "front"],
    help="使用するカメラ (default: wrist front)",
)
parser.add_argument("--step_hz", type=int, default=60, help="シミュレーションのステップレート Hz (default: 60)")
parser.add_argument(
    "--dataset_file",
    type=str,
    default="./datasets/pick_orange/pick_orange.hdf5",
    help="出力ファイルパス (default: ./datasets/pick_orange/pick_orange.hdf5)",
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

import leisaac.tasks  # noqa: F401 — register environments
import torch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import TerminationTermCfg
from isaaclab_tasks.utils import parse_env_cfg
from leisaac.datagen.state_machine import PickOrangeStateMachine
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
DEVICE_TYPE = "so101_state_machine"


# ---------------------------------------------------------------------------
# Environment configuration
# ---------------------------------------------------------------------------


def configure_env(args):
    """Build and configure the environment cfg based on CLI arguments."""
    env_cfg = parse_env_cfg(TASK_NAME, device=args.device, num_envs=args.num_envs)
    env_cfg.use_teleop_device(DEVICE_TYPE)
    env_cfg.seed = args.seed if args.seed is not None else int(time.time())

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

    return env_cfg


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------


def main():
    print("=" * 60)
    print("  PickOrange Data Collection")
    print("=" * 60)
    print(f"  Cameras : {args_cli.cameras}")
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

    setup_recorder(
        env, env_cfg,
        use_lerobot_recorder=args_cli.use_lerobot_recorder,
        lerobot_repo_id=args_cli.lerobot_dataset_repo_id,
        lerobot_fps=args_cli.lerobot_dataset_fps,
    )

    rate_limiter = RateLimiter(args_cli.step_hz)

    if hasattr(env, "initialize"):
        env.initialize()

    sm = PickOrangeStateMachine()
    sm.setup(env)
    env.reset()
    sm.reset()

    # Resume tracking
    resume_count = 0
    if args_cli.resume:
        resume_count = env.recorder_manager._dataset_file_handler.get_num_episodes()
        print(f"[INFO] Resuming from existing dataset with {resume_count} episodes.")
    recorded_count = resume_count

    handler = InterruptHandler()

    try:
        while simulation_app.is_running() and not simulation_app.is_exiting() and not handler.interrupted:
            with torch.inference_mode():
                if env.cfg.dynamic_reset_gripper_effort_limit:
                    dynamic_reset_gripper_effort_limit_sim(env, DEVICE_TYPE)

                if sm.is_episode_done:
                    # --- Episode finished ---
                    try:
                        success = sm.check_success(env)
                    except Exception as e:
                        print(f"[WARN] Success check failed: {e}")
                        success = False

                    status = "SUCCESS" if success else "FAILED"
                    print(f"[Episode] {status}")

                    if success:
                        mark_episode_status(env, True)
                        recorded_count += 1
                    else:
                        mark_episode_status(env, False)

                    # Sync count with recorder
                    actual = env.recorder_manager.exported_successful_episode_count + resume_count
                    if actual > recorded_count:
                        recorded_count = actual
                    print(f"[Progress] {recorded_count}/{args_cli.num_demos} demos recorded")

                    # Check completion
                    if args_cli.num_demos > 0 and recorded_count >= args_cli.num_demos:
                        print(f"\n[DONE] All {args_cli.num_demos} demos collected!")
                        # Flush the last episode before exiting
                        env.recorder_manager.export_episodes([0])
                        break

                    env.reset()
                    sm.reset()
                    mark_episode_status(env, False)
                else:
                    # --- Step the state machine ---
                    sm.pre_step(env)
                    actions = sm.get_action(env)
                    env.step(actions)
                    sm.advance()

                rate_limiter.sleep(env)

            if handler.interrupted:
                break

    except Exception as e:
        import traceback

        print(f"\n[ERROR] {e}")
        traceback.print_exc()
    finally:
        handler.restore()
        if hasattr(env.recorder_manager, "finalize"):
            env.recorder_manager.finalize()
        env.close()
        simulation_app.close()

    print(f"\n[Summary] Recorded {recorded_count} episodes -> {args_cli.dataset_file}")


if __name__ == "__main__":
    main()
