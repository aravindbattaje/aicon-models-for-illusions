# Computational model for "Illusion 2: Silencing by Motion"

This folder contains the computational model for the illusion "Silencing by Motion" as described in the paper "An Information Processing Pattern from Robotics Predicts Unknown Properties of the Human Visual System".

## Setup

The Python environment for this model is managed with [uv](https://docs.astral.sh/uv/). If you don't have it yet, please install it following the [official instructions](https://docs.astral.sh/uv/getting-started/installation/).

Then, from within this folder (`illusion_2`), run:
```bash
uv sync
```
This installs a suitable Python version (3.13) if necessary, and creates a virtual environment in `.venv` with all dependencies at the exact versions recorded in `uv.lock`.

All commands below are prefixed with `uv run`, which runs them inside that environment (no need to activate it manually).

Generating new stimuli (scripts in `generate_stimuli`, also used by `run_experiments_XXX.py`) additionally requires a Java runtime. Please see [generate_stimuli/README.md](./generate_stimuli/README.md) for details. This is NOT needed to run the model on the stimuli provided in `input_stimuli`.

## Running the model

The main model is fully setup in `models.py`. This model can be run in several ways depending on the use case. When running multiple experiments over a wide range of input parameters, one can use `run_experiments_XXX.py`. However, the simplest is to use `run_once_on_stimuli_files.py`, to run the model on a set of stimuli files available on the disk.

Usage of `run_once_on_stimuli_files.py`:
```
$ uv run python run_once_on_stimuli_files.py --help
usage: run_once_on_stimuli_files.py [-h] {sanity_check_2dots_move,sanity_check_2dots_static,sanity_check_14dots_move,direct_random_pure_rotation,direct_regular_pure_rotation,direct_random_rotation_and_1dpingpong,direct_random_rotation_and_randomwalk,direct_square_rotation_and_walk,direct_random_rotation_different_speeds,example_pure_rotation,example_pingpong,example_rotation_and_randomwalk}

╭─ options ───────────────────────────────────╮
│ -h, --help                                  │
│       show this help message and exit       │
╰─────────────────────────────────────────────╯
╭─ subcommands ───────────────────────────────╮
│ (required)                                  │
│   • sanity_check_2dots_move                 │
│   • sanity_check_2dots_static               │
│   • sanity_check_14dots_move                │
│   • direct_random_pure_rotation             │
│   • direct_regular_pure_rotation            │
│   • direct_random_rotation_and_1dpingpong   │
│   • direct_random_rotation_and_randomwalk   │
│   • direct_square_rotation_and_walk         │
│   • direct_random_rotation_different_speeds │
│   • example_pure_rotation                   │
│   • example_pingpong                        │
│   • example_rotation_and_randomwalk         │
╰─────────────────────────────────────────────╯
```

The different subcommands here correspond to different types of input stimuli. The `sanity_check_XXX` and `example_XXX` correspond to stimuli that are provided with this repository within the `input_stimuli` folder. The `direct_XXX` correspond to stimuli that can be generated using the scripts in `generate_stimuli` folder.

To run the model on say `example_pure_rotation` with default experiment settings, please run the following command:
```bash
uv run python run_once_on_stimuli_files.py example_pure_rotation
```

To run the model with additional plots, please run it with an extra option:
```bash
uv run python run_once_on_stimuli_files.py example_pure_rotation --visu-config.plot-level ALL
```

You can find additional options to run the model in the usage instructions for _that_ subcommand. That is,
```
$ uv run python run_once_on_stimuli_files.py example_pure_rotation --help
usage: run_once_on_stimuli_files.py example_pure_rotation
       [-h] [--name STR] [--io-config.input-stimuli-dir PATH]
       [--io-config.input-img-glob STR]
       [--io-config.resize-input-imgs | 
--io-config.no-resize-input-imgs]
       [--io-config.resize-input-img-size INT INT]
       [--io-config.input-objdata-glob STR]
       [--io-config.order-input-by-number | 
--io-config.no-order-input-by-number]
       [--io-config.output-toplevel-dir PATH]
       [--logging-config.log-level {DEBUG,INFO,WARNING,ERROR,CRITICAL}]
       [--logging-config.log-to-file | --logging-config.no-log-to-file]
       [--logging-config.log-format STR]
       [--visu-config.plot | --visu-config.no-plot]
       [--visu-config.plot-level {BASIC,MORE,EVEN_MORE,ALL}]
       [--visu-config.files-config.img-eff-input STR]
       [--visu-config.files-config.object-motion STR]
       [--visu-config.files-config.object-luminance STR]
       [--num-steps INT] [--progress-bar | --no-progress-bar]
       [--use-gt-dxdt | --no-use-gt-dxdt] [--use-cuda | --no-use-cuda]

╭─ arguments ─────────────────────────────────────────────────────────╮
│ -h, --help                                                          │
│     show this help message and exit                                 │
│ --name STR                                                          │
│     Name of the experiment. This will also be the name of directory │
│     inside `output_toplevel_dir`. (default: example_pure_rotation)  │
│ --num-steps INT                                                     │
│     Number of steps of the experiment: If -1, the experiment will   │
│     run until completion (roughly number of images in stimuli). If  │
│     >0, the experiment will run for min(specified number of steps,  │
│     total steps). (default: -1)                                     │
│ --progress-bar, --no-progress-bar                                   │
│     If True, a bar indicating the progress of the experiment will   │
│     be shown. (default: True)                                       │
│ --use-gt-dxdt, --no-use-gt-dxdt                                     │
│     If True, ground truth dx/dt will be used in the model. If       │
│     motion filter in the model only accumulates from the 'slow'     │
│     path, then without ground truth dx/dt, for faster speeds, there │
│     will be significant delay in the motion estimation. (default:   │
│     False)                                                          │
│ --use-cuda, --no-use-cuda                                           │
│     If True, CUDA will be used for PyTorch, if available (default:  │
│     False)                                                          │
╰─────────────────────────────────────────────────────────────────────╯
╭─ io-config arguments ───────────────────────────────────────────────╮
│ Input/Output configuration                                          │
│ ─────────────────────────────────────────────────────────────────── │
│ --io-config.input-stimuli-dir PATH                                  │
│     Directory containing input stimuli (both images and other       │
│     data). (default:                                                │
│     /home/aravind/Projects/project-02-computational-models/illusio… │
│ --io-config.input-img-glob STR                                      │
│     Glob pattern to match input image files. (default: 'img*.png')  │
│ --io-config.resize-input-imgs, --io-config.no-resize-input-imgs     │
│     If True, resize input images to `resize_input_img_size`.        │
│     (default: True)                                                 │
│ --io-config.resize-input-img-size INT INT                           │
│     Size (width, height) to which input images will be resized.     │
│     (default: 200 200)                                              │
│ --io-config.input-objdata-glob STR                                  │
│     Glob pattern to match object information metadata files.        │
│     (default: 'img*.json')                                          │
│ --io-config.order-input-by-number,                                  │
│ --io-config.no-order-input-by-number                                │
│     If True, sort files in the glob by the trailing number in the   │
│     filename. (default: True)                                       │
│ --io-config.output-toplevel-dir PATH                                │
│     Top-level directory where all output data will be stored.       │
│     (default:                                                       │
│     /home/aravind/Projects/project-02-computational-models/illusio… │
╰─────────────────────────────────────────────────────────────────────╯
╭─ logging-config arguments ──────────────────────────────────────────╮
│ Logging configuration                                               │
│ ─────────────────────────────────────────────────────────────────── │
│ --logging-config.log-level {DEBUG,INFO,WARNING,ERROR,CRITICAL}      │
│     (default: INFO)                                                 │
│ --logging-config.log-to-file, --logging-config.no-log-to-file       │
│     If True, logging will be done to a file. The file will be       │
│     located at: experiment_dir / 'experiment_log.log' (default:     │
│     False)                                                          │
│ --logging-config.log-format STR                                     │
│     Format of the log messages. (default: '[%(levelname)s]          │
│     %(message)s')                                                   │
╰─────────────────────────────────────────────────────────────────────╯
╭─ visu-config arguments ─────────────────────────────────────────────╮
│ Visualization configuration                                         │
│ ─────────────────────────────────────────────────────────────────── │
│ --visu-config.plot, --visu-config.no-plot                           │
│     If True, the results will be plotted (default: True)            │
│ --visu-config.plot-level {BASIC,MORE,EVEN_MORE,ALL}                 │
│     (default: BASIC)                                                │
╰─────────────────────────────────────────────────────────────────────╯
╭─ visu-config.files-config arguments ────────────────────────────────╮
│ Visualization files configuration                                   │
│ ─────────────────────────────────────────────────────────────────── │
│ --visu-config.files-config.img-eff-input STR                        │
│     Glob pattern to identify effective input image files (default:  │
│     'eff_input_*.png')                                              │
│ --visu-config.files-config.object-motion STR                        │
│     Glob pattern to identify motion mean image files (default:      │
│     'object_motion_mean_*.png')                                     │
│ --visu-config.files-config.object-luminance STR                     │
│     Glob pattern to identify luminance mean image files (default:   │
│     'object_luminance_mean_*.png')                                  │
╰─────────────────────────────────────────────────────────────────────╯
```

**GENERAL NOTE: For almost all scripts in this folder, please use the `--help` option to get more information on the available options!!!**

## Examining the model output

You can visualize the frame-by-frame output created by the model using the script `interactive_visualizer.py`. This will open up a GUI where you can scrub through each input-output. The script can be run as follows:
```bash
uv run python interactive_visualizer.py output/example_pure_rotation
```
The last argument corresponds to the output directory of the model run (e.g., produced in the last stage using `run_once_on_stimuli_files.py`).

You can also plot the individual object's luminance over time, the corresponding frequency spectrum and the aggregated frequency spectrum in the stimuli sequence using `plot_experiment_data.py`. This script can be run as follows:
```bash
uv run python plot_experiment_data.py output/example_pure_rotation
```
Please make sure to use appropriate options. An important option is `--only-aggregate-plots` to show only the aggregated information instead of plots on individual dots.

## Internal

The model was originally developed and maintained at: https://github.com/aravindbattaje/silencing_by_motion_restart

The package `all_your_bayes` (library that stands in for AICON) is also maintained separately and usually sub-repoed into new model instances. But for ease of use in publication and licensing, it is simply copied here. The repo for `all_your_bayes` can be found at: https://github.com/aravindbattaje/all_your_bayes
