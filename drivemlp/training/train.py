import argparse
import os
import shutil

import ray
from gymnasium.envs.registration import VectorizeMode
from ray import tune
from ray.air.integrations.wandb import WandbLoggerCallback
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.core.rl_module.rl_module import RLModuleSpec
from ray.tune.registry import register_env

from drivemlp.model.encoder import FastCustomPPOCatalog
from drivemlp.nuplan_env.registry import make_env_ray
from drivemlp.training.lr_scheduler import cosine_annealing_with_restarts
from drivemlp.training.ppo_learner import FastPPOTorchLearner


class CheckpointCopyCallback(tune.Callback):
    """Copies each checkpoint to a remote/target directory as soon as it is saved."""

    def __init__(self, dest_base_dir):
        self.dest_base_dir = dest_base_dir
        self._copied = set()

    def on_trial_save(self, iteration, trials, trial, **info):
        checkpoint = trial.checkpoint
        if not checkpoint or not checkpoint.path or checkpoint.path in self._copied:
            return
        self._copied.add(checkpoint.path)
        src = checkpoint.path
        trial_name = os.path.basename(os.path.dirname(src))
        checkpoint_name = os.path.basename(src)
        dest = os.path.join(self.dest_base_dir, trial_name, checkpoint_name)
        print(f"Copying checkpoint from {src} to {dest}")
        shutil.copytree(src, dest, dirs_exist_ok=True)


def ray_train(hyperparams):
    if not ray.is_initialized():
        print("Ray not already initialized, initializing now")
        ray.init(log_to_driver=False)
    else:
        print("Ray already initialized, skipping init")

    env_name = "drivemlp_train_env_v7"
    register_env(env_name, make_env_ray)

    lr_schedule = [
        [
            timestep,
            cosine_annealing_with_restarts(
                timestep,
                initial_lr=hyperparams.get("initial_lr", 5e-5),
                min_lr=hyperparams.get("min_lr", 1e-5),
                t_0=hyperparams.get("cosine_t_0", 101_000_000),
                t_mult=hyperparams.get("cosine_t_mult", 1.5),
            ),
        ]
        for timestep in range(0, hyperparams["num_env_steps_sampled_lifetime"] + 1, 100000)
    ]
    if len(lr_schedule) < 2:
        lr_schedule.append([hyperparams["num_env_steps_sampled_lifetime"], hyperparams.get("min_lr", 1e-5)])

    config = (
        PPOConfig()
        .environment(env=env_name, env_config=hyperparams)
        .env_runners(
            num_env_runners=hyperparams["num_env_runners"],
            rollout_fragment_length="auto",
            gym_env_vectorize_mode=VectorizeMode.ASYNC,
            num_envs_per_env_runner=2,
            sample_timeout_s=3000,
        )
        .rl_module(
            rl_module_spec=RLModuleSpec(catalog_class=FastCustomPPOCatalog, model_config={"vf_share_layers": False})
        )
        .training(
            train_batch_size=hyperparams["train_batch_size"],
            minibatch_size=512,
            lr=lr_schedule,
            gamma=hyperparams.get("gamma", 0.7),
            lambda_=0.5,
            use_gae=True,
            clip_param=0.2,
            num_epochs=10,
            learner_config_dict={
                **hyperparams.get("learner_config", {}),
                "figar_enabled": bool((hyperparams.get("figar_config") or {}).get("enabled", False)),
            },
        )
        .learners(
            num_learners=hyperparams["num_learners"],
            num_gpus_per_learner=1,
        )
        .debugging(log_level="ERROR")
        .framework(framework="torch")
    )

    config._learner_class = FastPPOTorchLearner

    if hyperparams["use_wandb"]:
        callback_list = [
            WandbLoggerCallback(
                project="DriveMLP",
                log_config=False,
                name=hyperparams["run_name"],
                config_exclude_keys=["env_config", "samples"],
                excludes=["env_config", "samples"],
                upload_timeout=3000,
                settings={"init_timeout": 300},
            )
        ]
    else:
        callback_list = []

    if hyperparams.get("copy_checkpoint_to"):
        dest_base_dir = hyperparams["copy_checkpoint_to"] + hyperparams["run_name"]
        callback_list.append(CheckpointCopyCallback(dest_base_dir))

    checkpoint_every_n_steps = 5_000_000
    checkpoint_frequency = max(1, int(checkpoint_every_n_steps / hyperparams["train_batch_size"]))

    results = tune.Tuner(
        "PPO",
        param_space=config,
        run_config=tune.RunConfig(
            stop={"num_env_steps_sampled_lifetime": hyperparams["num_env_steps_sampled_lifetime"]},
            storage_path="file://" + os.path.abspath("./logs/trained_models/"),
            checkpoint_config=tune.CheckpointConfig(checkpoint_frequency=checkpoint_frequency, checkpoint_at_end=True),
            callbacks=callback_list,
        ),
    ).fit()

    return results


def parse_args():
    parser = argparse.ArgumentParser(description="Train DriveMLP with PPO on nuPlan scenarios")
    parser.add_argument("--run-name", default="DriveMLP", help="W&B run name")
    parser.add_argument("--prefix", required=True, help="Path to LZ4 scenario dataset")
    parser.add_argument("--n-scenarios", type=int, required=True, help="Number of scenarios in dataset")
    parser.add_argument("--map-pack-folder", required=True, help="Path to precomputed map packs")
    parser.add_argument("--local-cache-folder", default=None, help="Local cache for scenario data")
    parser.add_argument("--num-env-runners", type=int, default=46)
    parser.add_argument("--num-learners", type=int, default=4)
    parser.add_argument("--train-batch-size", type=int, default=98304)
    parser.add_argument("--total-steps", type=int, default=100_000_000)
    parser.add_argument("--gamma", type=float, default=0.7)
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--copy-checkpoint-to", default=None, help="Copy checkpoints to this directory")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    hp = {
        "use_wandb": not args.no_wandb,
        "run_name": args.run_name,
        "num_env_runners": args.num_env_runners,
        "train_batch_size": args.train_batch_size,
        "num_learners": args.num_learners,
        "num_env_steps_sampled_lifetime": args.total_steps,
        "n_scenarios": args.n_scenarios,
        "prefix": args.prefix,
        "local_cache_folder": args.local_cache_folder,
        "map_pack_folder": args.map_pack_folder,
        "copy_checkpoint_to": args.copy_checkpoint_to,
        "learner_config": {
            "gae_value_chunk_size": 512,
            "skip_grad_finite_checks": True,
            "fused_optimizer": True,
            "compile_module": False,
        },
        "gamma": args.gamma,
        "figar_config": {
            "enabled": False,
            "durations": [5, 10, 20],
            "gamma_base": 0.9651,
            "decision_penalty": 0.0,
        },
    }

    ray_train(hp)
    print("DONE")
