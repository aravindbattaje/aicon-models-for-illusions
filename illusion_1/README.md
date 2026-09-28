# Computational model for "Illusion 1: Fill-in Color After-Effect Illusion"

This folder contains the computational model for the fill-in color after-effect illusion as described in the paper "An Information Processing Pattern from Robotics Predicts Unknown Properties of the Human Visual System".

## Setup

The Python environment for this model is managed with [uv](https://docs.astral.sh/uv/). If you don't have it yet, please install it following the [official instructions](https://docs.astral.sh/uv/getting-started/installation/).

Then, from within this folder (`illusion_1`), run:
```bash
uv sync
```
This installs a suitable Python version (3.13) if necessary, and creates a virtual environment in `.venv` with all dependencies at the exact versions recorded in `uv.lock`. The model runs on CPU, so no GPU-specific setup is needed.

All commands below are prefixed with `uv run`, which runs them inside that environment (no need to activate it manually).

## Running the model

The model is setup and run from the script `main.py` using a specified experiment configuration. Different experiment (including the sequence of images provided as input to the model) configurations are available in the `run_configs` folder. An example usage is shown below:
```bash
uv run python main.py -c run_configs/original_default.ini
```

Obtain other usage settings for this script using `-h` flag:
```
$ uv run python main.py -h
usage: main.py [-h] -c CFG [-n] [-p] [-x]

Fillin aftereffect simulator

options:
  -h, --help            show this help message and exit
  -c, --cfg CFG         configuration file (/path/to/cfg.ini)
  -n, --no-plot         turn off plotting
  -p, --pretty-plot     turn on pretty plotting (ineffective if -n/--no-plot
                        specified)
  -x, --no-save-metadata
                        turn off storing metadata in results
```

The output of the model, typically a frame-by-frame visualization of different parts of the system, is stored in the `runs` folder using the name specified in the configuration file.

The exploratory notebook in `misc` needs a few additional dependencies (Jupyter, SciPy), which can be installed and used with:
```bash
uv run --group notebook jupyter notebook
```

## Internal

This model was originally developed and maintained at: https://github.com/aravindbattaje/simulate_fillin_aftereffect