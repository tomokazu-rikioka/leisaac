"""scripts/ 共通ヘルパーモジュール.

collect_pick_orange.py / teleop_pick_orange.py で共有するユーティリティを集約。
Isaac Sim 依存のインポートは関数内で遅延ロードする。
"""

from __future__ import annotations

import os
import signal
import time
from typing import TYPE_CHECKING

import torch
from isaaclab.envs import DirectRLEnv, ManagerBasedRLEnv
from isaaclab.managers import DatasetExportMode, TerminationTermCfg
from leisaac.enhance.managers import EnhanceDatasetExportMode, StreamingRecorderManager

if TYPE_CHECKING:
    pass


# ---------------------------------------------------------------------------
# Rate limiter
# ---------------------------------------------------------------------------


class RateLimiter:
    """Enforce a target loop rate in Hz."""

    def __init__(self, hz: int):
        self.hz = hz
        self.last_time = time.time()
        self.sleep_duration = 1.0 / hz
        self.render_period = min(0.0166, self.sleep_duration)

    def sleep(self, env):
        next_wakeup = self.last_time + self.sleep_duration
        while time.time() < next_wakeup:
            time.sleep(self.render_period)
            env.sim.render()
        self.last_time += self.sleep_duration
        if self.last_time < time.time():
            while self.last_time < time.time():
                self.last_time += self.sleep_duration


# ---------------------------------------------------------------------------
# Episode status
# ---------------------------------------------------------------------------


def mark_episode_status(env: ManagerBasedRLEnv | DirectRLEnv, success: bool):
    """Mark current episode as success/failure for the recorder."""
    if hasattr(env, "termination_manager"):
        env.termination_manager.set_term_cfg(
            "success",
            TerminationTermCfg(
                func=lambda env, s=success: torch.full(
                    (env.num_envs,), s, dtype=torch.bool, device=env.device
                )
            ),
        )
        env.termination_manager.compute()
    elif hasattr(env, "_get_dones"):
        env.cfg.return_success_status = success


# ---------------------------------------------------------------------------
# Camera helpers
# ---------------------------------------------------------------------------


def disable_camera(scene_cfg, camera_name: str):
    """Remove a camera from the scene configuration."""
    if hasattr(scene_cfg, camera_name):
        setattr(scene_cfg, camera_name, None)


def disable_camera_observation(obs_cfg, camera_name: str):
    """Remove a camera observation term from the policy observations."""
    if hasattr(obs_cfg, "policy") and hasattr(obs_cfg.policy, camera_name):
        setattr(obs_cfg.policy, camera_name, None)


# ---------------------------------------------------------------------------
# Physics helpers
# ---------------------------------------------------------------------------


def disable_gravity_on_robot(stage):
    """Disable gravity on all rigid-body prims whose path contains 'Robot'."""
    from pxr import PhysxSchema, UsdPhysics

    for prim in stage.Traverse():
        if "Robot" in str(prim.GetPath()) and prim.HasAPI(UsdPhysics.RigidBodyAPI):
            PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateDisableGravityAttr(True)


# ---------------------------------------------------------------------------
# Signal handling
# ---------------------------------------------------------------------------


class InterruptHandler:
    """Graceful Ctrl+C handler that sets a flag instead of raising."""

    def __init__(self):
        self.interrupted = False
        self._original = signal.signal(signal.SIGINT, self._handler)

    def _handler(self, signum, frame):
        self.interrupted = True
        print("\n[INFO] Ctrl+C detected. Finishing up...")

    def restore(self):
        signal.signal(signal.SIGINT, self._original)


# ---------------------------------------------------------------------------
# Recording configuration
# ---------------------------------------------------------------------------


def configure_recording(env_cfg, dataset_file: str, resume: bool, use_lerobot_recorder: bool):
    """Configure the recorder section of *env_cfg* based on user options.

    Creates the output directory if needed and validates resume / fresh-start
    conditions.
    """
    output_dir = os.path.dirname(dataset_file)
    output_file_name = os.path.splitext(os.path.basename(dataset_file))[0]
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    if use_lerobot_recorder:
        if resume:
            env_cfg.recorders.dataset_export_mode = EnhanceDatasetExportMode.EXPORT_SUCCEEDED_ONLY_RESUME
        else:
            env_cfg.recorders.dataset_export_mode = DatasetExportMode.EXPORT_SUCCEEDED_ONLY
    else:
        if resume:
            env_cfg.recorders.dataset_export_mode = EnhanceDatasetExportMode.EXPORT_ALL_RESUME
            assert os.path.exists(dataset_file), (
                f"Dataset file not found: {dataset_file}\n"
                "Remove --resume to create a new dataset."
            )
        else:
            env_cfg.recorders.dataset_export_mode = DatasetExportMode.EXPORT_ALL
            assert not os.path.exists(dataset_file), (
                f"Dataset file already exists: {dataset_file}\n"
                "Use --resume to append, or delete the file."
            )

    env_cfg.recorders.dataset_export_dir_path = output_dir
    env_cfg.recorders.dataset_filename = output_file_name


# ---------------------------------------------------------------------------
# Recorder setup
# ---------------------------------------------------------------------------


def setup_recorder(env, env_cfg, *, use_lerobot_recorder: bool,
                   lerobot_repo_id: str | None = None, lerobot_fps: int = 30):
    """Replace the default recorder manager on *env*."""
    del env.recorder_manager
    if use_lerobot_recorder:
        from leisaac.enhance.datasets.lerobot_dataset_handler import LeRobotDatasetCfg
        from leisaac.enhance.managers.lerobot_recorder_manager import LeRobotRecorderManager

        dataset_cfg = LeRobotDatasetCfg(
            repo_id=lerobot_repo_id,
            fps=lerobot_fps,
        )
        env.recorder_manager = LeRobotRecorderManager(env_cfg.recorders, dataset_cfg, env)
    else:
        env.recorder_manager = StreamingRecorderManager(env_cfg.recorders, env)
        env.recorder_manager.flush_steps = 100
        env.recorder_manager.compression = "lzf"
