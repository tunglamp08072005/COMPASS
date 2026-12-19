"""Command-line entry point: ``python -m hit_mac_b``.

Examples
--------
Smoke test (tiny, no wandb)::

    python -m hit_mac_b --total-env-steps 5000 --rollout-length 8 \
        --eval-interval 5 --eval-episodes 2 --log-interval 1 --wandb-mode disabled

Full benchmark run with W&B tracing::

    python -m hit_mac_b \
        --env-config MATE-4v8-9.yaml --seed 0 --total-env-steps 10000000 \
        --wandb-project mate-hit-mac --wandb-group benchmark-4v8-9 \
        --run-name hitmac-seed0 --eval-interval 50 --eval-episodes 5
"""

from __future__ import annotations

import argparse
import dataclasses

import torch

from hit_mac_b.config import HitMACConfig, make_env
from hit_mac_b.evaluate import evaluate
from hit_mac_b.models import HitMACCoordinator
from hit_mac_b.trainer import train


def build_config(args: argparse.Namespace) -> HitMACConfig:
    overrides = {
        field.name: getattr(args, field.name)
        for field in dataclasses.fields(HitMACConfig)
        if getattr(args, field.name, None) is not None
    }
    return HitMACConfig(**overrides)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(prog='python -m hit_mac_b', description=__doc__)

    # environment
    p.add_argument('--env-config', dest='env_config', type=str, help='MATE config YAML name.')
    p.add_argument('--reward-type', dest='reward_type', type=str, choices=['dense', 'sparse'])
    p.add_argument('--opponent', type=str, choices=['greedy', 'heuristic', 'random'])
    p.add_argument('--frame-skip', dest='frame_skip', type=int)
    p.add_argument('--seed', type=int)

    # model
    p.add_argument('--hidden-dim', dest='hidden_dim', type=int)

    # training
    p.add_argument('--total-env-steps', dest='total_env_steps', type=int)
    p.add_argument('--num-envs', dest='num_envs', type=int,
                   help='Synchronous parallel envs (bigger, decorrelated A2C batch).')
    p.add_argument('--rollout-length', dest='rollout_length', type=int)
    p.add_argument('--gamma', type=float)
    p.add_argument('--gae-lambda', dest='gae_lambda', type=float)
    p.add_argument('--lr', dest='learning_rate', type=float)
    p.add_argument('--no-anneal-lr', dest='anneal_lr', action='store_false', default=None,
                   help='Disable linear LR annealing (default: anneal to 0).')
    p.add_argument('--entropy-coef', dest='entropy_coef', type=float)
    p.add_argument('--value-coef', dest='value_coef', type=float)
    p.add_argument('--max-grad-norm', dest='max_grad_norm', type=float)
    # Option B: separate (higher) policy learning rate
    p.add_argument('--actor-lr', dest='actor_lr', type=float,
                   help='Policy param-group LR (>= base lr). Set == lr to match hit_mac/ baseline.')
    p.add_argument('--actor-lr-scope', dest='actor_lr_scope', choices=['head', 'trunk'],
                   help="'head' = policy output layer only (safe); 'trunk' = + shared encoder.")
    p.add_argument('--device', type=str, help='cpu | cuda | mps')

    # logging / eval / io
    p.add_argument('--log-interval', dest='log_interval', type=int)
    p.add_argument('--save-interval', dest='save_interval', type=int)
    p.add_argument('--eval-interval', dest='eval_interval', type=int)
    p.add_argument('--eval-episodes', dest='eval_episodes', type=int)
    p.add_argument('--output-dir', dest='output_dir', type=str)
    p.add_argument('--run-name', dest='run_name', type=str)

    # wandb
    p.add_argument('--wandb-project', dest='wandb_project', type=str)
    p.add_argument('--wandb-group', dest='wandb_group', type=str)
    p.add_argument('--wandb-name', dest='wandb_name', type=str)
    p.add_argument('--wandb-mode', dest='wandb_mode', type=str,
                   choices=['online', 'offline', 'disabled'])

    # modes
    p.add_argument('--eval-only', action='store_true',
                   help='Skip training; evaluate a checkpoint (requires --load).')
    p.add_argument('--load', type=str, help='Checkpoint .pt to load for --eval-only.')

    return p.parse_args()


def main() -> None:
    args = parse_args()
    config = build_config(args)

    if args.eval_only:
        assert args.load, '--eval-only requires --load <checkpoint.pt>.'
        env = make_env(config)
        env.seed(config.seed + 10_000)
        model = HitMACCoordinator(env.feature_dim, hidden_dim=config.hidden_dim)
        state = torch.load(args.load, map_location='cpu')
        model.load_state_dict(state['model'])
        metrics = evaluate(model, config, num_episodes=config.eval_episodes, env=env)
        env.close()
        for key, value in metrics.items():
            print(f'{key}: {value:.4f}')
        return

    train(config)


if __name__ == '__main__':
    main()
