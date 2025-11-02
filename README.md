# simple-grpo-ray

A simple GRPO implementation with Ray for asynchronous, distributed training.

## Overview

This project is a modified version of [simple_GRPO](https://github.com/lsdefine/simple_GRPO) by lsdefine, adapted to use Ray for asynchronous distributed training with multiple rollout actors.

## Key Features

- **Asynchronous Training**: Uses Ray for parallel rollout collection and policy updates
- **Multiple Rollout Actors**: Multiple RolloutActor instances can run in parallel
- **Distributed Execution**: Actors run on separate processes/GPUs

## Installation

```bash
# Install uv if you haven't already
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install dependencies
uv sync

# Note: math_verify may need to be installed separately from the original simple_GRPO repository
```

## Usage

### Basic Training

```bash
uv run python grpo.py
```

### Custom Configuration

```bash
uv run python grpo.py --config config.yaml
```

### Configuration Options

Key configuration parameters (can be overridden via YAML):

- `MODEL_NAME`: Model to use (default: "Qwen/Qwen2.5-7B")
- `MAX_STEPS`: Number of training steps (default: 200)
- `BATCH_SIZE`: Batch size for training (default: 10)
- `GROUP_SIZE`: Number of outputs per prompt (default: 8)
- `RAY_NUM_ROLLOUT_ACTORS`: Number of parallel rollout actors (default: 1)
- `NUM_GPUS_ROLLOUT`: GPU allocation per rollout actor (default: 0.3)
- `NUM_GPUS_LEARNER`: GPU allocation for learner (default: 1.0)
- `NUM_GPUS_REF`: GPU allocation for reference model (default: 0.3)

### Ray Setup

The code uses Ray for distributed execution. Ray will automatically initialize a local cluster if not already running. For multi-node setups, configure Ray cluster separately.

## Acknowledgments

This codebase is based on [simple_GRPO](https://github.com/lsdefine/simple_GRPO) (Apache License 2.0) by lsdefine.

## License

This project is licensed under Apache License 2.0. See [LICENSE](LICENSE) for details.
