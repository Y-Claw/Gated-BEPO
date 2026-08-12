#!/usr/bin/env bash
set -euo pipefail

# Minimal visual Gated-BEPO entry point for Sokoban.
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/../.." && pwd)
cd "$REPO_ROOT"

ulimit -u 65536
# Qwen2.5-VL uses an 80-wide attention head in its vision tower. XFORMERS is
# required, and vLLM's paged KV cache needs a 256-token block with this backend.
export VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-XFORMERS}
export HYDRA_FULL_ERROR=${HYDRA_FULL_ERROR:-1}
export RAY_USE_MULTIPROCESSING_CPU_COUNT=${RAY_USE_MULTIPROCESSING_CPU_COUNT:-1}
export JAVA_TOOL_OPTIONS=${JAVA_TOOL_OPTIONS:--Xmx512m}
unset RAY_ADDRESS || true

ENGINE=${ENGINE:-vllm}
MODEL_PATH=${MODEL_PATH:-Qwen/Qwen2.5-VL-3B-Instruct}
DATA_DIR=${DATA_DIR:-$HOME/data/verl-agent/visual}
STEP_ADVANTAGE_W=${STEP_ADVANTAGE_W:-1.5}
BEPO_ETA_MIN=${BEPO_ETA_MIN:-0.5}
EXP_NAME=${EXP_NAME:-gated_bepo_w${STEP_ADVANTAGE_W}_sokoban_qwen2.5_vl_3b_eta${BEPO_ETA_MIN}_msn_seed${SEED:-0}_step150}
OUTPUT_DIR=${OUTPUT_DIR:-checkpoints/gated_bepo_sokoban/$EXP_NAME}

if [[ "${SKIP_PREPARE:-0}" != "1" ]]; then
    python3 -m examples.data_preprocess.prepare \
        --mode visual \
        --local_dir "${DATA_ROOT:-$HOME/data/verl-agent}" \
        --train_data_size "${TRAIN_DATA_SIZE:-32}" \
        --val_data_size "${VAL_DATA_SIZE:-128}"
fi

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=bepo \
    algorithm.gamma=0.95 \
    algorithm.use_kl_in_reward=false \
    algorithm.gigpo.mode=mean_std_norm \
    algorithm.gigpo.step_advantage_w="$STEP_ADVANTAGE_W" \
    algorithm.bepo.gamma="${BEPO_GAMMA:-0.95}" \
    algorithm.bepo.lambda="${BEPO_LAMBDA:-0.8}" \
    algorithm.bepo.use_gae=true \
    algorithm.bepo.max_iter="${BEPO_MAX_ITER:-20}" \
    algorithm.bepo.tol="${BEPO_TOL:-1e-6}" \
    algorithm.bepo.init=mc \
    algorithm.bepo.step_cost=0.0 \
    algorithm.bepo.combine_mode=add \
    algorithm.bepo.normalize_step=true \
    algorithm.bepo.clip_advantage=null \
    algorithm.bepo.min_traj_per_uid=1 \
    algorithm.bepo.fallback=gigpo \
    algorithm.bepo.gate_mode=hard \
    algorithm.bepo.exclude_invalid_edges=false \
    algorithm.bepo.eta_min="$BEPO_ETA_MIN" \
    algorithm.bepo.gate_min_state_count="${BEPO_GATE_MIN_STATE_COUNT:-2}" \
    algorithm.bepo.gate_min_successors="${BEPO_GATE_MIN_SUCCESSORS:-2}" \
    algorithm.bepo.gate_use_group_skew=false \
    data.train_files="$DATA_DIR/train.parquet" \
    data.val_files="$DATA_DIR/test.parquet" \
    data.train_batch_size="${TRAIN_DATA_SIZE:-32}" \
    data.val_batch_size="${VAL_DATA_SIZE:-128}" \
    data.max_prompt_length=1024 \
    data.max_response_length=512 \
    data.filter_overlong_prompts=true \
    data.truncation=error \
    data.image_key=images \
    data.return_raw_chat=true \
    actor_rollout_ref.model.path="$MODEL_PATH" \
    actor_rollout_ref.model.use_remove_padding=true \
    actor_rollout_ref.model.enable_gradient_checkpointing=true \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.ppo_mini_batch_size="${PPO_MINI_BATCH_SIZE:-64}" \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="${PPO_MICRO_BATCH_SIZE:-8}" \
    actor_rollout_ref.actor.use_kl_loss=true \
    actor_rollout_ref.actor.kl_loss_coef=0.01 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.fsdp_config.param_offload=false \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=false \
    actor_rollout_ref.actor.use_invalid_action_penalty=true \
    actor_rollout_ref.actor.invalid_action_penalty_coef=0.1 \
    actor_rollout_ref.rollout.name="$ENGINE" \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=16 \
    actor_rollout_ref.rollout.tensor_model_parallel_size="${TP_SIZE:-2}" \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.enable_chunked_prefill=false \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.block_size=256 \
    actor_rollout_ref.rollout.enforce_eager=false \
    actor_rollout_ref.rollout.free_cache_engine=false \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.4 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=true \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=16 \
    actor_rollout_ref.ref.fsdp_config.param_offload=true \
    env.env_name=Sokoban \
    env.seed="${SEED:-0}" \
    env.max_steps="${ENV_MAX_STEPS:-15}" \
    env.rollout.n="${GROUP_SIZE:-8}" \
    env.sokoban.mode=rgb_array \
    env.resources_per_worker.num_cpus="${NUM_CPUS_PER_ENV_WORKER:-0.06}" \
    trainer.critic_warmup=0 \
    trainer.logger="${TRAINER_LOGGER:-['console','wandb']}" \
    trainer.project_name=verl_agent_sokoban \
    trainer.experiment_name="$EXP_NAME" \
    trainer.n_gpus_per_node="${N_GPUS:-2}" \
    trainer.nnodes=1 \
    trainer.save_freq="${SAVE_FREQ:-150}" \
    trainer.test_freq="${TEST_FREQ:-10}" \
    trainer.default_local_dir="$OUTPUT_DIR" \
    trainer.total_epochs="${TOTAL_TRAINING_STEPS:-150}" \
    trainer.total_training_steps="${TOTAL_TRAINING_STEPS:-150}" \
    trainer.val_before_train=true \
    "$@"
