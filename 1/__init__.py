"""Refactored multiclass training package."""

try:
    from .trainer import TrainingConfig, clone_config, print_training_config, run_training, run_training_pipeline
except ImportError:
    from trainer import TrainingConfig, clone_config, print_training_config, run_training, run_training_pipeline

__all__ = [
    "TrainingConfig",
    "clone_config",
    "print_training_config",
    "run_training",
    "run_training_pipeline",
]
