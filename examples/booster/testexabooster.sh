#!/usr/bin/env bash

TF_USE_LEGACY_KERAS=1 python -m exarl.driver \
    --env ExaBoosterDiscrete-v0 \
    --agent DQN-v0 \
    --workflow sync \
    --model_type MLP \
    --n_episodes 10 \
    --n_steps 5 \
    --output_dir examples/booster/results
