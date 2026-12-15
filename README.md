![](EXARL.png)

# Easily eXtendable Architecture for Reinforcement Learning

A scalable software framework for reinforcement learning that provides scientists and non-ML experts with a readily available, easily modifiable set of RL components.

[![License](https://img.shields.io/badge/License-BSD_3--Clause-blue.svg)](https://opensource.org/licenses/BSD-3-Clause)
<!-- [![Documentation Status](https://readthedocs.org/projects/exarl/badge/?version=latest)](https://exarl.readthedocs.io/en/latest/?badge=latest) -->

[Complete documentation](https://exarl.readthedocs.io/en/latest/index.html) is available.

## What's New -- v0.2.0 (12/15/2026)
 - **Raised dependency versions** to target Python 3.12+ and newer versions of TensorFlow/Keras.
 - **Application examples** have been streamlined and placed in in `examples/`
 - **Minor bug fixes** across DQN, profiling, installation scripts and docs.
 
## Software Requirement

- Python 3.12 or newer
- The EXARL framework is built on [OpenAI Gym](https://gym.openai.com)
- Package dependencies are listed in `setup/setup.py`.
- This document assumes you are running at the top directory

## Directory Organization

```
├── setup/setup.py              Package metadata and dependencies
├── scripts/                    Scripts for launching runs
└── exarl/
    ├── __init__.py             Public base classes and ExaLearner
    ├── config/                 learner_cfg.json and component configuration
    │   ├── agent_cfg/
    │   ├── model_cfg/
    │   ├── env_cfg/
    │   └── workflow_cfg/
    ├── base/                   Agent, communicator, environment and workflow interfaces
    │   ├── agent_base.py       ExaAgent
    │   ├── comm_base.py        ExaComm
    │   ├── data_exchange.py    Data exchange interface
    │   ├── dataset_base.py     BufferDataset
    │   ├── env_base.py         ExaEnv
    │   ├── learner_base.py     ExaLearner
    │   └── workflow_base.py    ExaWorkflow
    ├── driver/__main__.py      Training entry point
    ├── candlelib/              CANDLE utilities
    ├── agents/agent_vault/     Agent implementations, including DQN and DDPG
    ├── envs/env_vault/         Gym environments
    ├── workflows/workflow_vault/   Synchronous, asynchronous, RMA and random workflows
    └── utils/                  Configuration, logging, profiling and reward analysis
```

## Installing

- Clone the repository
- Note: This repository uses git large file system (lfs) for storing data. Install Git LFS before cloning the repository.

```
git lfs install
git clone --recursive https://github.com/exalearn/EXARL.git
cd EXARL
git lfs pull
```

- EXARL uses MPI and GPU accelerated versions of TF/PyTorch/Keras when available.
- From the repository root, with your Python 3.12 or newer virtual environment active, install EXARL and its declared dependencies in editable mode. See the GitHub wiki for platform-specific build instructions.

```
python -m pip install -e setup/
```

## Configuration Files

Configuration files such as `exarl/config/learner_cfg.json` are searched for in the
following directories:

1. (current working directory)/exarl/config
2. ~/.exarl/config
3. (site-packages dir)/exarl/config

If you would like to run EXARL from outside the source directory, you may
install the config files with exarl or copy them into EXARL's config directory
in your home directory. Run these commands from the repository root:

```console
$ mkdir -p ~/.exarl/config
$ cp -R exarl/config/. ~/.exarl/config/
```

## [CANDLE](https://github.com/ECP-CANDLE/Candle) functionality is built into EXARL

- Add/modify the learner parameters in `EXARL/exarl/config/learner_cfg.json`\
  Example

```json
{
    "agent": "DQN-v0",
    "env": "ExaCartPoleStatic-v0",
    "workflow": "async",
    "n_episodes": 50,
    "n_steps": 10,
    "output_dir": "./results_dir/",
    "process_per_env": 1,
    "model_type": "LSTM",
    "action_type": "variable",
    "log_level": [3, 3],
    "profile": "none"
}
```

- Add/modify the agent parameters in `EXARL/exarl/config/agent_cfg/<AgentName>.json`\
  Example

```json
{
    "gamma": 0.75,
    "epsilon": 0.9,
    "epsilon_min": 0.01,
    "epsilon_decay": 0.999,
    "learning_rate": 0.001,
    "batch_size": 5,
    "tau": 0.5,
    "nactions": 10,
    "priority_scale": 0.0,
    "mem_length": 1000,
    "xla": "True"
}
```

DQN supports `MLP` and `LSTM` as its `model_type`.

- Add/modify the model parameters in `EXARL/exarl/config/model_cfg/<ModelName>.json`\
  MLP example

```json
{
    "dense" : [64, 128],
    "activation" : "relu",
    "optimizer" : "adam",
    "out_activation" : "linear",
    "loss" : "mse"
}
```

- Add/modify the environment parameters in `EXARL/exarl/config/env_cfg/<EnvName>.json`\
  Example for `ExaWaterClusterDiscrete-v0`:

```json
{
    "env_input_name": "W12_geoms_highestE.xyz",
    "env_schnet_model_name" : "best_model"
}
```

- Add/modify the workflow parameters in `EXARL/exarl/config/workflow_cfg/<WorkflowName>.json`\
  Example

```json
{
    "learner_procs": 1,
    "process_per_env": 1
}
```

For each component, CANDLE looks for an appropriately named JSON file. For example, the learner configuration above selects `agent_cfg/DQN-v0.json`, `model_cfg/LSTM.json`, `env_cfg/ExaCartPoleStatic-v0.json`, and `workflow_cfg/async.json` under `exarl/config/`. If a file is missing, CANDLE loads the corresponding `default_*_cfg.json`.

## Running EXARL using MPI

The bundled driver is `exarl/driver/__main__.py`. From the repo root, launch it with MPI and give CANDLE parameters on the command line. This example runs CartPole with one learner and one actor:

```bash
mpiexec -np 2 python exarl/driver --env ExaCartPoleStatic-v0 --agent DQN-v0 --workflow async --model_type MLP
```

The following example demonstrates how to write a custom driver. It runs training, reports the longest elapsed time across ranks, and saves the reward plot:

```python
import time
import numpy as np
import exarl as erl
from exarl.utils import analyze_reward

learner = erl.ExaLearner()
comm = erl.ExaComm.global_comm
start = time.perf_counter()
learner.run()
elapsed = np.float64(time.perf_counter() - start)
longest = comm.reduce(elapsed, max, 0)
if comm.rank == 0:
    print("Maximum elapsed time =", longest)
    analyze_reward.save_reward_plot()
```

Inside an environment or agent, use `erl.ExaComm.env_comm` or `erl.ExaComm.agent_comm` for the corresponding group.

### Using parameters set in CANDLE configuration/get parameters from terminal

- To obtain the parameters from JSON file/set in terminal using CANDLE, use the following lines:

```
import exarl.utils.candleDriver as cd
cd.run_params # dictionary containing all parameters
```

- Individual parameters are accessed using the corresponding key \
  E.g.-

```
gamma = cd.run_params['gamma']  # DQN discount factor
```

## Creating custom environments

- EXARL uses OpenAI gym environments
- The ExaEnv class in `EXARL/exarl/base/env_base.py` inherits from OpenAI GYM Wrapper class for including added functionality.
- Environments inherit from gym.Env

```
import gym

class FooEnv(gym.Env):
    ...
```

- Register the environment in `EXARL/exarl/envs/__init__.py`

```
from gym.envs.registration import register

register(
    id='fooEnv-v0',
    entry_point='exarl.envs.env_vault:FooEnv',
)
```

- Set `env` to `fooEnv-v0` in the learner configuration. The learner creates the environment with `gym.make()` and wraps it with `ExaEnv`.
- The file `EXARL/exarl/envs/env_vault/__init__.py` should include

```
from exarl.envs.env_vault.foo_env import FooEnv
```

where EXARL/exarl/envs/env_vault/foo_env.py is the file containing your environment

### Using environment written in a lower level language

The example below computes pi using MPI. Its C implementation and Python wrapper both use a `double` return value. The C implementation includes the header so the compiler checks that its declaration and definition agree.

`computePI.h`

```
#define MPICH_SKIP_MPICXX 1
#define OMPI_SKIP_MPICXX 1
#include <mpi.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif
  extern double compute_pi(int, MPI_Comm);
#ifdef __cplusplus
}
#endif
```

computePI.c:

```
#include "computePI.h"

double compute_pi(int N, MPI_Comm new_comm)
{
  int rank, size;
  MPI_Comm_rank(new_comm, &rank);
  MPI_Comm_size(new_comm, &size);

  double h, s, x;
  h = 1.0 / (double) N;
  s = 0.0;
  for(int i=rank; i<N; i+=size)
  {
    x = h * ((double)i + 0.5);
    s += 4.0 / (1.0 + x*x);
  }
  return (s * h);
}
```

- Compile the C/C++ code and create a shared object (\*.so file)
- Create a python wrapper (Ctypes wrapper is shown) \
  \
  computePI.py:

```
from mpi4py import MPI
import ctypes
import os

_libdir = os.path.dirname(__file__)

if MPI._sizeof(MPI.Comm) == ctypes.sizeof(ctypes.c_int):
    MPI_Comm = ctypes.c_int
else:
    MPI_Comm = ctypes.c_void_p
_lib = ctypes.CDLL(os.path.join(_libdir, "libcomputePI.so"))
_lib.compute_pi.restype = ctypes.c_double
_lib.compute_pi.argtypes = [ctypes.c_int, MPI_Comm]

def compute_pi(N, comm):
    comm_ptr = MPI._addressof(comm)
    comm_val = MPI_Comm.from_address(comm_ptr)
    myPI = _lib.compute_pi(ctypes.c_int(N), comm_val)
    return myPI
```

- Place this test beside the wrapper and shared library shown above \
  test_computePI.py:

```
from mpi4py import MPI
import computePI as cp

def main():
    comm = MPI.COMM_WORLD
    myrank = comm.Get_rank()
    nprocs = comm.Get_size()

    if myrank == 0:
        N = 100
    else:
        N = None

    N = comm.bcast(N, root=0)
    num = 4
    color = int(myrank/num)
    newcomm = comm.Split(color, myrank)

    mypi = cp.compute_pi(N, newcomm)
    pi = newcomm.reduce(mypi, op=MPI.SUM, root=0)

    newrank = newcomm.rank
    if newrank==0:
        print(pi)

if __name__ == '__main__':
    main()

```

## Creating custom agents

- EXARL extends OpenAI gym's environment registration to agents
- Agents inherit from exarl.ExaAgent

```
import exarl

class FooAgent(exarl.ExaAgent):
    def __init__(self, env, is_learner):
        ...
```

`ExaAgent` declares seven abstract methods: `get_weights`, `set_weights`, `train`, `action`, `load`, `save`, and `has_data`. Implement them with the arguments used by your workflow. Workflows can also require additional methods. For example, the synchronous training loop calls `remember`, `generate_data`, and `target_train`. See `exarl/agents/agent_vault/dqn.py` for a working implementation.

- Register the agent in `EXARL/exarl/agents/__init__.py`

```
from exarl.agents.registration import register

register(
    id='fooAgent-v0',
    entry_point='exarl.agents.agent_vault:FooAgent',
)
```

- Set `agent` to `fooAgent-v0` in the learner configuration. The learner calls `exarl.agents.make()` with the environment and learner role.
- The file `EXARL/exarl/agents/agent_vault/__init__.py` should include

```
from exarl.agents.agent_vault.foo_agent import FooAgent
```

where EXARL/exarl/agents/agent_vault/foo_agent.py is the file containing your agent

## Creating custom workflows

- EXARL also extends OpenAI gym's environment registration to workflows
- Workflows inherit from exarl.ExaWorkflow

```
import exarl

class FooWorkflow(exarl.ExaWorkflow):
    def run(self, learner):
        ...
```

- Register the workflow in `EXARL/exarl/workflows/__init__.py`

```
from exarl.workflows.registration import register

register(
    id='fooWorkflow-v0',
    entry_point='exarl.workflows.workflow_vault:FooWorkflow',
)
```

- Set `workflow` to `fooWorkflow-v0` in the learner configuration. The learner creates it with `exarl.workflows.make()`.
- The file `EXARL/exarl/workflows/workflow_vault/__init__.py` should include

```
from exarl.workflows.workflow_vault.foo_workflow import FooWorkflow
```

where EXARL/exarl/workflows/workflow_vault/foo_workflow.py is the file containing your workflow

## Base classes

- Base classes are provided for agents, environments, workflows, and learner in the directory `EXARL/exarl/base/`
- Users can inherit from the corresponding agent, environment, and workflow base classes

## Debugging, Timing, and Profiling

- Function decorators are provided for debugging, timing, and profiling EXARL.
- Debugger captures the function signature and return values.
- Timer prints execution time in seconds.
- Either line_profiler or memory_profiler can be used for profiling the code.
  - Profiler can be selected in `learner_cfg.json` or using the command line argument `--profile`.
  - Options for profiling are `line`, `mem`, or `none`.
- Function decorators can be used as shown below:

```
from exarl.utils.profile import *

@DEBUG
def my_func(*args, **kwargs):
    ...

@TIMER
def my_func(*args, **kwargs):
    ...

@PROFILE
def my_func(*args, **kwargs):
    ...
```

- Profiling writes `Profile/line_profile.txt` or `Profile/mem_profile.txt` under the configured output directory.

## Cite this software

```
@misc{EXARL,
  author = {Vinay Ramakrishnaiah, Malachi Schram, Joshua Suetterlein, Jamal Mohd-Yusof, Thomas Flynn, Ted Fujimoto, Sayan Ghosh, Michael Grosskopf, Yunzhi Huang, Ai Kagawa, Sumathi Lakshmiranganatha, Himanshu Sharma, Christine Sweeney, Shinjae Yoo},
  title = {Easily eXtendable Architecture for Reinforcement Learning (EXARL)},
  year = {2020},
  publisher = {GitHub},
  journal = {GitHub repository},
  howpublished = {\url{https://github.com/exalearn/EXARL}},
}
```

## Contacts

If you have any questions or concerns regarding EXARL, please contact Thomas Flynn (tflynn@bnl.gov).
