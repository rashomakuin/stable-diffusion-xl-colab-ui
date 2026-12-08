from StableDiffusionXLColabUI.utils import (
    image_saver,
    pipeline_selector,
    run_generation,
    vae_loader,
    scheduler_selector,
)
from compel import Compel, ReturnedEmbeddingsType
from diffusers.utils import load_image, make_image_grid
from IPython.display import display, clear_output
from huggingface_hub import login
import ipywidgets as widgets
import random
import torch
import json
import time
import gc
import os

# Global variable
main = None

# Variables to avoid loading the same model or pipeline twice
class MainVar:
    def __init__(self):
        self.pipeline = None
        self.vae_current = None

# Checking and returning an image
def inpaint_check(img):
    if img:
        try:
            image = load_image(img).convert("RGB").resize((1024,1024))
            return image
        except Exception as e:
            print(f"Unable to load {img}. Reason: {e}")
    else:
        print("Value must be a valid string for Inpainting, not empty string.")
    return None

# Saving the set parameters
def save_param(path, data):
    with open(path, 'w') as file:
        json.dump(data, file, indent=4)

# Initializing image generation
def run(values_in_list, hf_token, civit_token, ui, seed_list, dictionary, widgets_change, base_path, main_param):
    if not seed_list[1] and seed_list[0].value == -1:
        generator_seed = random.randint(1, 1000000000000)
    elif seed_list[1] and seed_list[0].value > -1:
        generator_seed = seed_list[0].value
    elif seed_list[0].value < -1:
        print("Seed cannot be less than -1. Randomizing the seed instead...")
        generator_seed = random.randint(1, 1000000000000)
    else:
        generator_seed = random.randint(1, 1000000000000)

    seed_list[0].value = generator_seed

    # VARIABLES
    #____________________________________________________________________________________________________________________________________________________________________________
    Prompt = values_in_list[0]
    Negative_Prompt = values_in_list[1]
    Model = values_in_list[2]

    Width = values_in_list[3]
    Height = values_in_list[4]
    Steps = values_in_list[5]
    Scale = values_in_list[6]
    Clip_Skip = values_in_list[7]

    Scheduler = values_in_list[8]
    Karras = values_in_list[9]
    V_Prediction = values_in_list[10]
    SGMUniform = values_in_list[11]
    Rescale_betas_to_zero_SNR = values_in_list[12]

    VAE_Link = values_in_list[13]
    VAE_Config = values_in_list[14]

    Inpainting_Image = values_in_list[15]
    Mask_Image = values_in_list[16]
    Inpainting = values_in_list[17]
    Inpainting_Strength = values_in_list[18]

    Images_per_Prompt = values_in_list[-1]

    HF_Token = hf_token
    Civit_Token = civit_token
    #____________________________________________________________________________________________________________________________________________________________________________

    # PREPROCESS
    #____________________________________________________________________________________________________________________________________________________________________________
    # Inpainting requires both the image and the mask
    if not Inpainting_Image or not Mask_Image:
        print("Inpainting requires both an image and a mask image. Please fill in the 'Inpainting Image' and 'Mask Image' fields.")
        return

    inpaint_image = inpaint_check(Inpainting_Image)
    mask_image = inpaint_check(Mask_Image)
    if not inpaint_image or not mask_image:
        print("Skipped generation: the Inpainting image or the mask could not be loaded.")
        return

    display(make_image_grid([inpaint_image, mask_image], rows=1, cols=2))

    # Logging in to HF hub if Hugging Face's token is not empty
    if hf_token:
      login(hf_token)

    # Saving the set parameters (first phase)
    save_param(f"{base_path}/Saved Parameters/{main_param}.json", dictionary)

    # Instantiating the variables
    global main
    if not main:
        main = MainVar()
    #____________________________________________________________________________________________________________________________________________________________________________

    # RUNNING
    #____________________________________________________________________________________________________________________________________________________________________________

    # Handling pipeline and model loading
    main.pipeline, used_pipeline = pipeline_selector.load_pipeline(
        main.pipeline,
        Model,
        widgets_change[1],
        hf_token=HF_Token,
        civit_token=Civit_Token,
        base_path=base_path
    )

    # Handling VAE
    if VAE_Link and (VAE_Link != main.vae_current or not main.vae_current):
        vae, loaded_vae = vae_loader.load_vae(
            main.vae_current,
            VAE_Link,
            VAE_Config,
            widgets_change[0],
            HF_Token,
            Civit_Token,
            base_path=base_path
        )
        main.vae_current = loaded_vae
        if vae is not None:
            main.pipeline.vae = vae

    # Xformer, generator, and safety checker
    # main.pipeline.enable_xformers_memory_efficient_attention()
    generator = torch.Generator("cpu").manual_seed(generator_seed)
    main.pipeline.safety_checker = None

    # Handling schedulers
    Scheduler_used = scheduler_selector.scheduler(
        main.pipeline,
        V_Prediction,
        Karras,
        Rescale_betas_to_zero_SNR,
        SGMUniform,
        Scheduler,
    )

    # Using prompt weighting with Compel
    compel = Compel(tokenizer=[main.pipeline.tokenizer, main.pipeline.tokenizer_2], text_encoder=[main.pipeline.text_encoder, main.pipeline.text_encoder_2], returned_embeddings_type=ReturnedEmbeddingsType.PENULTIMATE_HIDDEN_STATES_NON_NORMALIZED, requires_pooled=[False, True], truncate_long_prompts=False)
    conditioning, pooled = compel([Prompt, Negative_Prompt])

    # La imagen base DEBE ser RGB (3 canales)
    clean_img = load_image(Inpainting_Image).convert("RGB").resize((Width, Height))
    clean_img.save("/content/clean_inpaint_base.png")
    Inpainting_Image = "/content/clean_inpaint_base.png"

    # La máscara DEBE ser L (1 canal/escala de grises) para que el sistema la reduzca a 128
    clean_mask = load_image(Mask_Image).convert("L").resize((Width, Height))
    clean_mask.save("/content/clean_inpaint_mask.png")
    Mask_Image = "/content/clean_inpaint_mask.png"

    # Generating image
    prefix, image, gen_args = run_generation.generate(
        used_pipeline,
        conditioning,
        pooled,
        Steps,
        Width,
        Height,
        Scale,
        Clip_Skip,
        generator,
        Inpainting_Strength,
        Inpainting_Image,
        Mask_Image,
        Images_per_Prompt,
    )

    # Saving the image and resetting the output
    ui.clear_output()
    image_saver.save_image(
        image,
        Prompt,
        prefix,
        Scheduler_used,
        generator_seed,
        base_path,
    )

    # Saving the set parameters (second phase)
    save_param(f"{base_path}/Saved Parameters/{main_param}.json", dictionary)

    torch.cuda.empty_cache()
    gc.collect()
    #____________________________________________________________________________________________________________________________________________________________________________
