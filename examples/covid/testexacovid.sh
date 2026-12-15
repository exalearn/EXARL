#!/usr/bin/env bash

python -m exarl.driver \
    --env ExaCovid-v0 \
    --agent DQN-v0 \
    --workflow sync \
    --model_type MLP \
    --n_episodes 10 \
    --n_steps 5 \
    --output_dir examples/covid/results
