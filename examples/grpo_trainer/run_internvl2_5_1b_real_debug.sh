#!/usr/bin/env bash
set -xeuo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HOME="${HF_HOME:-/hy-tmp/.cache/huggingface}"
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-0}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export DEEPEYES_DEBUG_LOCAL_REWARD="${DEEPEYES_DEBUG_LOCAL_REWARD:-1}"

MODEL_PATH="${MODEL_PATH:-/hy-tmp/models/InternVL2_5-1B}"
DATA_DIR="${DATA_DIR:-/hy-tmp/data/deepeyes_real_debug}"
TRAIN_FILES="${TRAIN_FILES:-${DATA_DIR}/train.parquet}"
VAL_FILES="${VAL_FILES:-${DATA_DIR}/test.parquet}"

if [[ ! -d "${MODEL_PATH}" ]]; then
    echo "Model path not found: ${MODEL_PATH}" >&2
    exit 1
fi

if [[ ! -f "${TRAIN_FILES}" || ! -f "${VAL_FILES}" ]]; then
    python3 examples/data_preprocess/deepeyes_real_debug_subset.py \
        --input_dir /hy-tmp/data/DeepEyes-Datasets-47k \
        --output_dir "${DATA_DIR}"
fi

ray stop --force || true
trap 'ray stop --force || true' EXIT

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files="${TRAIN_FILES}" \
    data.val_files="${VAL_FILES}" \
    data.train_batch_size=1 \
    data.max_prompt_length=4096 \
    data.max_response_length=128 \
    data.filter_overlong_prompts=False \
    data.truncation=left \
    data.image_key=images \
    +data.num_workers=0 \
    +data.trust_remote_code=True \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    +actor_rollout_ref.model.trust_remote_code=True \
    +actor_rollout_ref.model.disable_fsdp=True \
    actor_rollout_ref.model.use_remove_padding=False \
    actor_rollout_ref.model.enable_gradient_checkpointing=False \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.ppo_mini_batch_size=1 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.use_torch_compile=False \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=4608 \
    actor_rollout_ref.rollout.name=hf \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    +actor_rollout_ref.rollout.micro_batch_size=1 \
    actor_rollout_ref.rollout.n=2 \
    algorithm.use_kl_in_reward=False \
    trainer.critic_warmup=0 \
    trainer.logger=['console'] \
    trainer.project_name='verl_real_debug' \
    trainer.experiment_name='internvl2_5_1b_real_debug_no_fsdp' \
    trainer.nnodes=1 \
    trainer.n_gpus_per_node=1 \
    trainer.val_before_train=False \
    trainer.test_freq=-1 \
    trainer.save_freq=-1 \
    trainer.total_epochs=1 \
    trainer.total_training_steps=1 \
    trainer.default_local_dir=/hy-tmp/checkpoints/verl_real_debug/internvl2_5_1b_real_debug_no_fsdp \
    ray_init.num_cpus=8 \
    "$@"
