from StableDiffusionXLColabUI.utils import downloader
from transformers.utils import logging
import time
import json
import os

# Load the save file
def load_param(filename):
    try:
        with open(filename, 'r') as f:
            params = json.load(f)
        return params
    except (FileNotFoundError, json.JSONDecodeError):
        return []

#Function to save parameters config (had to make separate JSON def to avoid confusion)
def save_param(path, data):
    with open(path, 'w') as file:
        json.dump(data, file)

# Return the default values for the parameters
def default_params():
  return {
        "inpaint": ["", "", "", 1024, 1024, 12, 6, 2, "Default (defaulting to the model)",
                     False, False, False, False, "", "", "", "", True, 0.9, 1
                   ],
    }

# Checking that the save file has the Inpainting structure expected by the UI
def is_valid_cfg(cfg):
    return isinstance(cfg, dict) and isinstance(cfg.get("inpaint"), list) and len(cfg["inpaint"]) == 20

def run():
    # Minimizing the Transformers' output
    logging.set_verbosity_error()

    # Everything is stored in Colab's temporary storage (/content). Google Drive is never mounted.
    os.makedirs("/content", exist_ok=True)
    base_path = "/content"

    os.makedirs(f"{base_path}/Saved Parameters", exist_ok=True)

    # Loading the save file
    cfg = None
    main_parameter_path = os.path.join(f"{base_path}/Saved Parameters/", "main_parameters.json")
    if os.path.exists(main_parameter_path):
        cfg = load_param(main_parameter_path)
        print(f"Found a config at {main_parameter_path}.")
    else:
        print("No saved config found. Defaulting...")

    # Validating the save file's content
    if not is_valid_cfg(cfg):
        cfg = default_params()
        save_param(main_parameter_path, cfg)
        time.sleep(1)

    # Update the model selection
    model = downloader.download_file(base_path=base_path, update=True)

    return cfg, base_path
