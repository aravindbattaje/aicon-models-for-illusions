# Computational model for "Illusion 1: Fill-in Color After-Effect Illusion"

This folder contains the computational model for the fill-in color after-effect illusion as described in the paper "An Information Processing Pattern from Robotics Predicts Unknown Properties of the Human Visual System".

## Setup

To run the models, please create a suitable running environment. This can be done using a virtual environment. Please ensure that you have Python 3.8 or higher installed on your system!

First create an environment using the following command:
```bash
python -m venv --prompt env_illusion_1 env
```

Then activate the environment:
```bash
# Linux
source env/bin/activate

# Windows (10 or higher)
.\env\Scripts\activate.ps1
```

Then install the dependencies using the following command for Linux+CUDA:
```bash
pip install -r requirements.txt
pip install jaxlib==0.3.15+cuda11.cudnn82 -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html
pip install jax==0.3.17 -f https://storage.googleapis.com/jax-releases/jax_releases.html
```
(Please note the dependencies above might need to be adapted for other configuration, e.g., Linux+CPU or Windows!)

## Running the model

The model is setup and run from the script `main.py` using a specified experiment configuration. Different experiment (including the sequence of images provided as input to the model) configurations are available in the `run_configs` folder. An example usage is shown below:
```bash
python main.py -c run_configs/original_default.ini
```

Obtain other usage settings for this script using `-h` flag:
```
$ python main.py -h                             
usage: main.py [-h] -c CFG [-n] [-p] [-x]

Fillin aftereffect simulator

optional arguments:
  -h, --help            show this help message and exit
  -c CFG, --cfg CFG     configuration file (/path/to/cfg.ini)
  -n, --no-plot         turn off plotting
  -p, --pretty-plot     turn on pretty plotting (ineffective if -n/--no-plot specified)
  -x, --no-save-metadata
                        turn off storing metadata in results
```

The output of the model, typically a frame-by-frame visualization of different parts of the system, is stored in the `runs` folder using the name specified in the configuration file.

## Internal

This model was originally developed and maintained at: https://github.com/aravindbattaje/simulate_fillin_aftereffect