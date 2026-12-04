<p align="center">
  <img src="docs/_static/gated-bepo-logo.webp" alt="Gated-BEPO" width="90%"><br>
  <a href="https://arxiv.org/abs/2608.06861">
    <img src="https://img.shields.io/badge/arXiv-Paper-red?style=flat-square&logo=arxiv" alt="arXiv Paper"></a>
  &nbsp;
  <a href="https://huggingface.co/collections/yanhongxi/gated-bepo">
    <img src="https://img.shields.io/badge/HuggingFace-Models-yellow?style=flat-square&logo=huggingface" alt="HuggingFace Models"></a>
  &nbsp;
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg?style=flat-square" alt="License"></a>
</p>

Gated-BEPO is a critic-free credit-assignment method for multi-turn LLM agents. It builds an empirical state-transition graph from grouped rollouts, estimates a Bellman-consistent state potential, and applies step-level advantages only where the collected trajectories provide enough branching evidence.

This repository contains the Gated-BEPO implementation on top of [verl-agent](https://github.com/langfengQ/verl-agent) and [veRL](https://github.com/volcengine/verl), together with minimal training entry points for ALFWorld, WebShop, and Sokoban.

Read the [Gated-BEPO paper](https://arxiv.org/abs/2608.06861) and download pretrained models and released checkpoints from the [Gated-BEPO collection on Hugging Face](https://huggingface.co/collections/yanhongxi/gated-bepo).

## News

- [2026.12] [Gated-BEPO](https://arxiv.org/abs/2608.06861) accepted at [AAAI 2027](https://aaai.org/conference/aaai/aaai-27/)! 🎉🎉🎉

## How it works

For each rollout group, Gated-BEPO:

1. groups steps into trajectories and reconstructs their temporal order;
2. builds an empirical MDP from observations, rewards, and terminal outcomes;
3. solves the empirical Bellman expectation equation by fixed-point iteration;
4. computes TD or GAE-style step advantages; and
5. enables step credit at states that are observed often enough with distinct successors.

The gated step advantage is combined with the episode-level group advantage.

The main implementation is in [`gigpo/core_bepo.py`](gigpo/core_bepo.py). Its trainer integration is in [`verl/trainer/ppo/ray_trainer.py`](verl/trainer/ppo/ray_trainer.py), and the default options are under `algorithm.bepo` in [`verl/trainer/config/ppo_trainer.yaml`](verl/trainer/config/ppo_trainer.yaml).

## Installation

The training stack requires Linux and NVIDIA GPUs. The environment packages may have additional system dependencies.

```bash
conda create -n gated-bepo python=3.12 -y
conda activate gated-bepo

pip install vllm==0.11.0
pip install flash-attn==2.7.4.post1 --no-build-isolation --no-cache-dir
pip install -e .
```

Install the environment you plan to use:

### ALFWorld

```bash
pip install gymnasium==0.29.1 stable-baselines3==2.6.0 alfworld
alfworld-download -f
```

### WebShop

WebShop requires Python 3.10. A separate environment is recommended.

```bash
conda create -n gated-bepo-webshop python=3.10 -y
conda activate gated-bepo-webshop
cd agent_system/environments/env_package/webshop/webshop
./setup.sh -d all
cd ../../../../..
pip install -e .
```

### Sokoban

```bash
pip install matplotlib gym==0.26.2 gym_sokoban==0.0.6
```

## Quick start

The scripts prepare small placeholder datasets by default and then start training:

```bash
bash examples/bepo_trainer/run_alfworld.sh
bash examples/bepo_trainer/run_webshop.sh
bash examples/bepo_trainer/run_sokoban.sh
```

Common settings can be supplied as environment variables:

```bash
MODEL_PATH=Qwen/Qwen2.5-1.5B-Instruct \
N_GPUS=4 \
GROUP_SIZE=8 \
TOTAL_TRAINING_STEPS=150 \
bash examples/bepo_trainer/run_alfworld.sh
```

You can also append any Hydra override directly:

```bash
bash examples/bepo_trainer/run_alfworld.sh \
    algorithm.bepo.gamma=0.95 \
    algorithm.bepo.lambda=0.9
```

Set `SKIP_PREPARE=1` and `DATA_DIR=/path/to/parquet/directory` to reuse existing `train.parquet` and `test.parquet` files.

## Evaluation

The release uses the same scripts for training and evaluation. To evaluate a Hugging Face checkpoint on ALFWorld, set `MODEL_PATH` to the checkpoint directory and run

```bash
MODEL_PATH=/path/to/alfworld-checkpoint \
  bash examples/bepo_trainer/run_alfworld.sh \
  trainer.val_only=true trainer.resume_mode=disable
```

`trainer.val_only=true` runs validation, reports metrics, and exits before training. `trainer.resume_mode=disable` prevents a previous training run from overriding the checkpoint selected by `MODEL_PATH`. For WebShop or Sokoban, use `run_webshop.sh` or `run_sokoban.sh` in the same directory with the corresponding checkpoint and the same two overrides.

## Project structure

```text
gigpo/core_bepo.py                 Gated-BEPO estimator
examples/bepo_trainer/             Minimal training entry points
tests/test_bepo.py                 Focused CPU tests
verl/trainer/ppo/ray_trainer.py    Trainer integration
verl/trainer/config/ppo_trainer.yaml
```

## Acknowledgements

This project is built on [verl-agent](https://github.com/langfengQ/verl-agent) and [veRL](https://github.com/volcengine/verl). The included agent environments are adapted from their respective upstream projects, including [ALFWorld](https://github.com/alfworld/alfworld), [WebShop](https://github.com/princeton-nlp/WebShop), and [gym-sokoban](https://github.com/mpSchrader/gym-sokoban).

## License

Licensed under the [Apache License 2.0](LICENSE). Third-party components remain subject to their own licenses.
