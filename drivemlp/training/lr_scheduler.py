import math


def cosine_annealing_with_restarts(timestep, initial_lr=3e-4, min_lr=1e-7, t_0=1000000, t_mult=2):
    """
    Cosine annealing with warm restarts learning rate schedule.

    Args:
        timestep: Current training timestep
        initial_lr: Initial learning rate
        min_lr: Minimum learning rate
        t_0: Initial restart period
        t_mult: Factor to multiply restart period after each restart
    """
    # Find which restart cycle we're in
    cycle = 0
    t_cur = timestep
    t_i = t_0

    while t_cur >= t_i:
        t_cur -= t_i
        cycle += 1
        t_i *= t_mult

    # Calculate cosine annealing within current cycle
    cos_factor = (1 + math.cos(math.pi * t_cur / t_i)) / 2
    lr = min_lr + (initial_lr - min_lr) * cos_factor

    return lr
