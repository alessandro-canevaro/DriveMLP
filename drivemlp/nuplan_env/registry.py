import gymnasium as gym


def make_env(
    prefix="",
    n_scenarios=0,
    local_cache_folder=None,
    map_pack_folder="",
) -> gym.Env:
    from drivemlp.nuplan_env.sim import FixedDurationWrapper, LightweightSimEnv
    from drivemlp.nuplan_env.wrappers import SimToModelWrapper

    base_env = LightweightSimEnv(
        prefix=prefix,
        n_scenarios=n_scenarios,
        local_cache_folder=local_cache_folder,
        map_pack_folder=map_pack_folder,
    )
    base_env = FixedDurationWrapper(base_env, d=10)
    base_env = SimToModelWrapper(base_env)
    return base_env


def make_env_ray(args):
    return make_env(
        prefix=args["prefix"],
        n_scenarios=args["n_scenarios"],
        local_cache_folder=args.get("local_cache_folder"),
        map_pack_folder=args.get("map_pack_folder", ""),
    )
