#!/usr/bin/env bash

python -m exarl.driver \
    --env ExaCH-v0 \
    --agent DQN-v0 \
    --workflow sync \
    --model_type MLP \
    --n_episodes 15 \
    --n_steps 5 \
    --gamma 0.99 \
    --batch_size 32 \
    --epsilon_decay 0.99 \
    --learning_rate 0.001 \
    --tau 0.1 \
    --length 10 \
    --target_dir ./exarl/envs/env_vault/env_data/ch/ \
    --output_dir examples/ch/results
