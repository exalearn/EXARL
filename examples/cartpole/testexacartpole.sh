#!/usr/bin/env bash

python -m exarl.driver \
    --env ExaCartPoleStatic-v0 \
    --agent DQN-v0 \
    --workflow sync \
    --model_type MLP \
    --n_episodes 50 \
    --n_steps 200 \
    --gamma 0.99 \
    --batch_size 32 \
    --epsilon_decay 0.99 \
    --learning_rate 0.001 \
    --tau 0.1 \
    --output_dir examples/cartpole/results
