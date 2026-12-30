"""Use NIST's evaluation reset distribution for checkpoint-free playback."""
from contextlib import closing

import gymnasium as gym
import torch
from isaaclab.app import launch_simulation
from isaaclab_rl.entrypoints.simple_agents import create_zero_action_policy
from isaaclab_tasks.utils import resolve_task_config


def run(task_id, args):
    cfg, _ = resolve_task_config(task_id, "", play_mode=True)
    cfg.scene.num_envs = 32
    cfg.seed = args.seed
    options = {"visualizer": [] if args.headless else ["kit"]}
    with launch_simulation(cfg, options), closing(gym.make(task_id, cfg=cfg)) as env:
        env.reset()
        policy = create_zero_action_policy(env)
        steps = 0
        with torch.inference_mode():
            while env.unwrapped.sim.is_running() and (args.steps is None or steps < args.steps):
                env.step(policy())
                steps += 1
        print(f"[NIST] {cfg.scene.num_envs} environments, {steps} steps")
    return 0
