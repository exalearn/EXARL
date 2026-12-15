# Running the EXARL examples

These instructions assume you have already setup EXARL with `python -m pip install -e setup/`. 

| Example            | Additional requirements                                                               |
|--------------------|---------------------------------------------------------------------------------------|
| CartPole           | None                                                                                  |
| Booster            | Legacy TensorFlow Keras, seaborn, and the Booster model and CSV                       |
| COVID              | PyDemic                                                                               |
| Cahn–Hilliard (CH) | ImageStructure,  `ch2d` solver bindings, and the CH target data                       |
| Water cluster      | PyTorch, SchNetPack 1.x, the compiled TTM potential, and the water model and geometry |


## Prepare the environment

Install packages from the package manager:

```bash
sudo apt-get install git git-lfs build-essential gfortran libboost-dev pkg-config \
    python3-dev openmpi-bin libopenmpi-dev curl unzip
```

Test mpi4py:

```bash
python -c 'import sys; print(sys.executable, sys.version)'
git lfs install
git lfs pull
python -c 'from mpi4py import MPI; print(MPI.Get_library_version())'
```

The following versions were confirmed to work together for the Python 3.12 CPU examples. 

```bash
python -m pip install 'tensorflow==2.21.0' 'tf-keras==2.21.0' 'numpy==2.4.6' \
    'scipy==1.18.0' 'pandas==3.0.3' matplotlib seaborn requests pybind11 meson ninja
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.13.0'
python -m pip install 'schnetpack==1.0.1' \
    'pydemic @ git+https://github.com/uiuc-covid19-modeling/pydemic.git@3c0af60c2ac7e0dbf722584f61c45f9a2f993521' \
    'image_structure @ git+https://github.com/exalearn/image_structure.git@3e1dce77b1dad94ea10a8a1b07c37c9e5fcf61ac'
```

## Build the two native extensions

The following commands build the modules in a scratch directory.

```bash
example_build=$(mktemp -d)
native_dir=$(python -c 'import sysconfig; print(sysconfig.get_path("platlib"))')
extension_suffix=$(python -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
```

### Cahn–Hilliard

Build Python bindings. These supply `ch2d.aligned_vector` and `ch2d.cahnhilliard`.

```bash
git clone --quiet https://github.com/exalearn/cahnhilliard_2d.git "$example_build/ch"
git -C "$example_build/ch" checkout --quiet 8b5841c26f009fdd983e1aa8e736eb605b0d1a84
(
    set -e
    cd "$example_build/ch/cpp/src"
    read -ra includes <<< "$(python -m pybind11 --includes)"
    flags=(-O2 -std=c++17 -fPIC -fopenmp -I. "${includes[@]}")
    g++ "${flags[@]}" -shared python/aligned_vector/py_aligned_vector.cpp \
        -o "aligned_vector$extension_suffix"
    g++ "${flags[@]}" -shared python/cahnhilliard/py_cahnhilliard.cpp \
        chparams.cpp utils_ch.cpp cahnhilliard.cpp cahnhilliard_thermal.cpp \
        cahnhilliard_thermal_nodiffusion.cpp run_ch_solver.cpp right_hand_side.cpp \
        -o "cahnhilliard$extension_suffix"
    mkdir -p "$native_dir/ch2d"
    cp python/__init__.py "aligned_vector$extension_suffix" \
        "cahnhilliard$extension_suffix" "$native_dir/ch2d/"
)
```

### Water cluster

Run the following to install the water cluster pre-requisites:

```bash
git clone --quiet https://github.com/exalearn/hydronet.git "$example_build/hydronet"
git -C "$example_build/hydronet" checkout --quiet ea9c8a3f855b82b875ffb0832088170d58160990
(
    set -e
    cd "$example_build/hydronet/ttm"
    curl -fL https://sites.uw.edu/wdbase/files/2019/01/pot_ttm-1p9hi7d.zip -o potential.zip
    unzip -qo potential.zip
    make -B -C pot_ttm -f ../Makefile.ttm all
    pot_dir="$PWD/pot_ttm"
    cd ttm
    python -m numpy.f2py -c --backend meson -m flib ttm_from_f2py.f90 \
        -I"$pot_dir" \
        "$pot_dir"/{model_mod,ttm2f_mod,ttm3f_mod,nasa_mod,math,smear,read_conf,nasa,potential_mod,dfpmin}.o
    mkdir -p "$native_dir/ttm"
    cp __init__.py ase.py "flib$extension_suffix" "$native_dir/ttm/"
)
```

Check the installed modules before starting training. 

```bash
python -c 'import image_structure, ch2d.aligned_vector, ch2d.cahnhilliard; print(ch2d.cahnhilliard.__file__)'
python -c 'from ttm.flib import ttm_from_f2py; from ttm.ase import TTMCalculator; from schnetpack import AtomsLoader'
python -c 'from pydemic.models import SEIRPlusPlusSimulation; import tf_keras'
```

## Train and plot

Run the commands from the EXARL repository root with your virtual environment active. 

### CartPole

```bash
bash examples/cartpole/testexacartpole.sh
python examples/plot.py exacartpole
```

### Booster

```bash
bash examples/booster/testexabooster.sh
python examples/plot.py exabooster
```

### COVID

```bash
bash examples/covid/testexacovid.sh
python examples/plot.py exacovid
```

### Cahn–Hilliard

```bash
bash examples/ch/testexach.sh
python examples/plot.py exach
```

### Water cluster

```bash
bash examples/water/testexawater.sh
python examples/plot.py exawater
```
