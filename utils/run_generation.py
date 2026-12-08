from PIL import Image

def generate(
    pipeline,
    conditioning,
    pooled,
    Steps,
    Width,
    Height,
    Scale,
    Clip_Skip,
    generator,
    Inpainting_Strength,
    inpaint_image,
    mask_image,
    Images_per_Prompt=1,
):
    # Main arguments
    generation_args_basic = {
        "prompt_embeds": conditioning[0:1],
        "pooled_prompt_embeds": pooled[0:1],
        "negative_prompt_embeds": conditioning[1:2],
        "negative_pooled_prompt_embeds": pooled[1:2],
        "num_inference_steps": Steps,
        "width": Width,
        "height": Height,
        "guidance_scale": Scale,
        "clip_skip": Clip_Skip,
        "generator": generator,
        "num_images_per_prompt": Images_per_Prompt
    }
    generation_arguments = dict(generation_args_basic)

    # Inpainting
    image_prefix = "[Inpainting]"
    generation_arguments["image"] = Image.open(inpaint_image)
    generation_arguments["mask_image"] = Image.open(mask_image)
    generation_arguments["strength"] = Inpainting_Strength

    image = pipeline(**generation_arguments)

    return image_prefix, image, generation_args_basic
