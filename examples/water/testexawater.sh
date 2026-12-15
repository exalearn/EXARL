#!/usr/bin/env bash

python -m exarl.driver \
    --env ExaWaterClusterDiscrete-v0 \
    --agent DQN-v0 \
    --workflow sync \
    --model_type MLP \
    --n_episodes 5 \
    --n_steps 3 \
    --output_dir examples/water/results
