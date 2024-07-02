# Author: Aravind Battaje

# To load silencing by motion model instance
from models import LuminanceSilencingByMotionModel

# Logging (required format would be setup by the model!)
import logging

# For progress bar
from tqdm import tqdm

# Config data structure and 
# multiple pre-defined configurations metastructure
from configs import ExperimentConfig
from configs import static_configs_dict

# Tyro stuff, i.e., config management and command line arguments
import tyro
from tyro.extras import ( 
    subcommand_type_from_defaults as generate_config_meta )
# First, generate the config meta-data as Tyro understands it
meta_config = generate_config_meta(static_configs_dict)
# Then pass it to Tyro to parse the command line arguments
config_args : ExperimentConfig = tyro.cli(meta_config)



# Create model instance
model = LuminanceSilencingByMotionModel(config_args)

# Run the experiment; the main loop
input_eff_length = model.input_data_length

if config_args.num_steps < 0:
    num_steps = input_eff_length
elif config_args.num_steps > input_eff_length:
    logging.warning(f"Requested {config_args.num_steps} steps, but only"
                    f" {input_eff_length} input stimuli available."
                    f" Will run for {input_eff_length} steps.")
    num_steps = input_eff_length
else:
    logging.info(f"Will run for {config_args.num_steps} steps"
                 f" instead of max. {input_eff_length} steps.")
    num_steps = config_args.num_steps

for step_ix in tqdm(
    range(num_steps),
    desc="Running model",
    disable=not config_args.progress_bar):

    model.step(step_ix)