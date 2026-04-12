"""EnvHubからロードした環境でランダムアクションを実行するサンプルスクリプト."""

import torch
from lerobot.envs.factory import make_env


def main():
    # Hubからのロード
    envs_dict = make_env("LightwheelAI/leisaac_env:envs/so101_pick_orange.py", n_envs=1, trust_remote_code=True)

    # 環境へのアクセス
    suite_name = next(iter(envs_dict))
    sync_vector_env = envs_dict[suite_name][0]

    # 同期ベクトルenvからisaac環境を取得
    env = sync_vector_env.envs[0].unwrapped

    # 他のgym環境と同じように使える
    obs, info = env.reset()
    try:
        while True:
            action = torch.tensor(env.action_space.sample())
            obs, reward, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                obs, info = env.reset()
    except KeyboardInterrupt:
        print("\n[INFO] Interrupted.")
    finally:
        env.close()


if __name__ == "__main__":
    main()
