"""Shared, dependency-free continuous-control settings for the launcher and training."""

SHIFTS = {
    "pointmaze": ["source", "mirror", "middle"],
    "halfcheetah": ["source", "gravity", "wind", "weak"],
    "ant": ["source", "disabled", "slip"],
    "reacher": ["source", "weak", "viscous"],
    "pendulum": ["source", "mass", "gravity", "weak"],
    "cartpole": ["source", "length", "mass", "weak"],
}

METHODS = ("log", "anchor", "maxent", "airl", "iq", "trirl")

SETTINGS = {
    "smoke": dict(
        width=32,
        batch=16,
        warmup=16,
        buffer=1024,
        expert=100,
        demos=96,
        fit=32,
        rounds=2,
        block=16,
        disc=8,
        replan=64,
        episodes=2,
    ),
    "pilot": dict(
        width=128,
        batch=128,
        warmup=500,
        buffer=60000,
        expert=40000,
        demos=5000,
        fit=2000,
        rounds=20,
        block=500,
        disc=100,
        replan=20000,
        episodes=8,
    ),
    "full": dict(
        width=256,
        batch=256,
        warmup=5000,
        buffer=500000,
        expert=1000000,
        demos=50000,
        fit=25000,
        rounds=100,
        block=2000,
        disc=250,
        replan=300000,
        episodes=30,
    ),
}
