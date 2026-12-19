import datetime
import os
import pprint
import time
import threading
import torch as th
from types import SimpleNamespace as SN
from utils.logging import Logger
from utils.timehelper import time_left, time_str
from os.path import dirname, abspath

from learners import REGISTRY as le_REGISTRY
from runners import REGISTRY as r_REGISTRY
from controllers import REGISTRY as mac_REGISTRY
from components.episode_buffer import ReplayBuffer
from components.transforms import OneHot

# from smac.env import StarCraft2Env

def get_agent_own_state_size(env_args):
    # sc_env = StarCraft2Env(**env_args)
    return  4 + sc_env.shield_bits_ally + sc_env.unit_type_bits

def run(_run, _config, _log):

    _config = args_sanity_check(_config, _log)

    args = SN(**_config)
    args.device = f"cuda:{args.gpu_id}" if args.use_cuda else "cpu"

    logger = Logger(_log)

    _log.info("Experiment Parameters:")
    experiment_params = pprint.pformat(_config,
                                       indent=4,
                                       width=1)
    _log.info("\n\n" + experiment_params + "\n")

    unique_token = "{}__{}".format(args.name, datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
    args.unique_token = unique_token
    if args.use_tensorboard:
        tb_logs_direc = os.path.join(dirname(dirname(dirname(abspath(__file__)))), "results", "tb_logs")
        tb_exp_direc = os.path.join(tb_logs_direc, "{}").format(unique_token)
        logger.setup_tb(tb_exp_direc)

    logger.setup_sacred(_run)

    run_sequential(args=args, logger=logger)

    print("Exiting Main")

    print("Stopping all threads")
    for t in threading.enumerate():
        if t.name != "MainThread":
            print("Thread {} is alive! Is daemon: {}".format(t.name, t.daemon))
            t.join(timeout=1)
            print("Thread joined")

    print("Exiting script")

    os._exit(0)


def evaluate_sequential(args, runner):

    for _ in range(args.test_nepisode):
        runner.run(test_mode=True)

    if args.save_replay:
        runner.save_replay()

    runner.close_env()

def run_sequential(args, logger):

    runner = r_REGISTRY[args.runner](args=args, logger=logger)

    env_info = runner.get_env_info()
    args.n_agents = env_info["n_agents"]
    args.n_actions = env_info["n_actions"]
    args.state_shape = env_info["state_shape"]
    args.accumulated_episodes = getattr(args, "accumulated_episodes", None)

    if getattr(args, 'agent_own_state_size', False):
        args.agent_own_state_size = get_agent_own_state_size(args.env_args)

    scheme = {
        "state": {"vshape": env_info["state_shape"]},
        "obs": {"vshape": env_info["obs_shape"], "group": "agents"},
        "actions": {"vshape": (1,), "group": "agents", "dtype": th.long},
        "avail_actions": {"vshape": (env_info["n_actions"],), "group": "agents", "dtype": th.int},
        "probs": {"vshape": (env_info["n_actions"],), "group": "agents", "dtype": th.float},
        "reward": {"vshape": (1,)},
        "terminated": {"vshape": (1,), "dtype": th.uint8},
    }
    groups = {
        "agents": args.n_agents
    }
    preprocess = {
        "actions": ("actions_onehot", [OneHot(out_dim=args.n_actions)])
    }

    # Keep replay buffer on CPU to avoid large upfront VRAM allocations.
    replay_device = "cpu"
    if not args.buffer_cpu_only and args.use_cuda:
        logger.console_logger.info("Using CPU replay buffer to prevent CUDA OOM; training batches are moved to GPU in micro-batches.")
    buffer = ReplayBuffer(
        scheme,
        groups,
        args.buffer_size,
        env_info["episode_limit"] + 1,
        preprocess=preprocess,
        device=replay_device,
    )
    mac = mac_REGISTRY[args.mac](buffer.scheme, groups, args)

    runner.setup(scheme=scheme, groups=groups, preprocess=preprocess, mac=mac)

    learner = le_REGISTRY[args.learner](mac, buffer.scheme, logger, args)

    if args.use_cuda:
        learner.cuda()

    if args.checkpoint_path:

        timesteps = []
        timestep_to_load = 0

        if not os.path.isdir(args.checkpoint_path):
            logger.console_logger.info("Checkpoint directory {} doesn't exist".format(args.checkpoint_path))
            return

        checkpoint_base = args.checkpoint_path
        direct_step_name = os.path.basename(os.path.normpath(args.checkpoint_path))
        if direct_step_name.isdigit():
            checkpoint_base = os.path.dirname(os.path.normpath(args.checkpoint_path))
            timesteps.append(int(direct_step_name))

        for name in os.listdir(checkpoint_base):
            full_name = os.path.join(checkpoint_base, name)
            if os.path.isdir(full_name) and name.isdigit():
                timesteps.append(int(name))

        if len(timesteps) == 0:
            logger.console_logger.info(
                "No timestep checkpoint directories found under {}".format(checkpoint_base)
            )
            return

        if args.load_step == 0:
            timestep_to_load = max(timesteps)
        else:
            timestep_to_load = min(timesteps, key=lambda x: abs(x - args.load_step))

        model_path = os.path.join(checkpoint_base, str(timestep_to_load))

        logger.console_logger.info("Loading model from {}".format(model_path))
        learner.load_models(model_path)
        runner.t_env = timestep_to_load

        if args.evaluate or args.save_replay:
            evaluate_sequential(args, runner)
            return

    episode = 0
    last_test_T = -args.test_interval - 1
    last_log_T = 0
    model_save_time = 0
    last_change_group_T = 0

    start_time = time.time()
    last_time = start_time
    last_fps_time = time.perf_counter()
    last_fps_t = runner.t_env

    logger.console_logger.info("Beginning training for {} timesteps".format(args.t_max))

    while runner.t_env < args.t_max:

        with th.no_grad():
            episode_batch = runner.run(test_mode=False)
            buffer.insert_episode_batch(episode_batch)

        if buffer.can_sample(args.batch_size):
            next_episode = episode + args.batch_size_run
            if args.accumulated_episodes and next_episode % args.accumulated_episodes != 0:
                continue

            episode_sample = buffer.sample(args.batch_size)

            max_ep_t = episode_sample.max_t_filled()
            episode_sample = episode_sample[:, :max_ep_t]

            # Micro-batch training to prevent OOM on GPU
            micro_batch_size = getattr(args, 'micro_batch_size', 16)
            num_micro_batches = (args.batch_size + micro_batch_size - 1) // micro_batch_size
            
            for mb_idx in range(num_micro_batches):
                mb_start = mb_idx * micro_batch_size
                mb_end = min((mb_idx + 1) * micro_batch_size, args.batch_size)
                
                episode_micro = episode_sample[mb_start:mb_end]
                if episode_micro is None:
                    logger.console_logger.warning(f"Micro-batch {mb_idx} is None, skipping")
                    continue
                
                # Move to GPU
                if episode_micro.device != th.device(args.device):
                    episode_micro = episode_micro.to(args.device)
                
                if episode_micro is None:
                    logger.console_logger.warning(f"Micro-batch {mb_idx} became None after .to(device), skipping")
                    continue
                
                learner.train(episode_micro, runner.t_env, episode)
                del episode_micro
                th.cuda.empty_cache()
            
            del episode_sample

        n_test_runs = max(1, args.test_nepisode // runner.batch_size)
        if (runner.t_env - last_test_T) / args.test_interval >= 1.0:

            logger.console_logger.info("t_env: {} / {}".format(runner.t_env, args.t_max))
            logger.console_logger.info("Estimated time left: {}. Time passed: {}".format(
                time_left(last_time, last_test_T, runner.t_env, args.t_max), time_str(time.time() - start_time)))
            last_time = time.time()

            last_test_T = runner.t_env
            for _ in range(n_test_runs):
                runner.run(test_mode=True)

        if args.save_model and (runner.t_env - model_save_time >= args.save_model_interval or model_save_time == 0):
            model_save_time = runner.t_env
            save_path = os.path.join(args.local_results_path, "models", args.unique_token, str(runner.t_env))
            os.makedirs(save_path, exist_ok=True)
            logger.console_logger.info("Saving models to {}".format(save_path))

            learner.save_models(save_path)

        if (runner.t_env - last_change_group_T) / args.change_group_interval >= 1.0:
            for i in range(args.change_group_batch_num):
                if buffer.can_sample(args.change_group_batch_size):
                    episode_sample = buffer.sample(args.change_group_batch_size)
                    max_ep_t = episode_sample.max_t_filled()
                    episode_sample = episode_sample[:, :max_ep_t]
                    micro_batch_size = min(
                        getattr(args, "micro_batch_size", 4),
                        args.change_group_batch_size,
                    )
                    for mb_start in range(0, args.change_group_batch_size, micro_batch_size):
                        mb_end = min(mb_start + micro_batch_size, args.change_group_batch_size)
                        episode_micro = episode_sample[mb_start:mb_end]
                        if episode_micro.device != th.device(args.device):
                            episode_micro = episode_micro.to(args.device)
                        learner.change_group(episode_micro, i)
                        del episode_micro
                    del episode_sample
            last_change_group_T = runner.t_env

        episode += args.batch_size_run

        if (runner.t_env - last_log_T) >= args.log_interval:
            now = time.perf_counter()
            elapsed = max(now - last_fps_time, 1e-8)
            logger.log_stat("fps", (runner.t_env - last_fps_t) / elapsed, runner.t_env)
            last_fps_time = now
            last_fps_t = runner.t_env
            logger.log_stat("episode", episode, runner.t_env)
            logger.print_recent_stats()
            last_log_T = runner.t_env

    runner.close_env()
    logger.console_logger.info("Finished Training")


def args_sanity_check(config, _log):
    config.setdefault("gpu_id", 0)

    if config["use_cuda"] and not th.cuda.is_available():
        config["use_cuda"] = False
        _log.warning("CUDA flag use_cuda was switched OFF automatically because no CUDA devices are available!")

    if config["use_cuda"]:
        gpu_count = th.cuda.device_count()
        if config["gpu_id"] < 0 or config["gpu_id"] >= gpu_count:
            _log.warning(
                f"Invalid gpu_id={config['gpu_id']} for {gpu_count} CUDA device(s). Falling back to gpu_id=0."
            )
            config["gpu_id"] = 0
        _log.info(f"Using CUDA device: cuda:{config['gpu_id']} ({th.cuda.get_device_name(config['gpu_id'])})")
        th.cuda.set_device(config["gpu_id"])

    if config["test_nepisode"] < config["batch_size_run"]:
        config["test_nepisode"] = config["batch_size_run"]
    else:
        config["test_nepisode"] = (config["test_nepisode"]//config["batch_size_run"]) * config["batch_size_run"]

    return config
