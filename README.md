# Loomis PAInter: Reconstructing the painting process

Wan Learns Painting, code for fine tuning WAN 2.1 and inference.

## Installation
This project uses uv to manage dependencies, please use following guide to install it: https://docs.astral.sh/uv/getting-started/installation/

### Create the Environment & Install Packages
Navigate to this project's root folder (where this README.md file is) in your terminal and run:
```.sh
uv sync
```
What does this do? This one command:
    1. Checks for a pyproject.toml or requirements.lock file.
    2. Creates a local virtual environment in a new folder named .venv.
    3. Installs all the required project packages into it.

### Activate the Virtual Environment
```.sh
source .venv/bin/activate
```

## Inference
This code shows how the painting process can be generated from a reference frame.

If you want to test it out in a Jupyter Notebook you can run following command:
```.sh
uv run --with jupyter jupyter lab --ip 0.0.0.0
```

Following code loads the pipeline from Hugging Face and generates a painting process for a reference image:

```.py
import torch
from diffusers import AutoencoderKLWan, WanImageToVideoPipeline
from diffusers.utils import export_to_video, load_image
from transformers import CLIPVisionModel
from huggingface_hub import hf_hub_download
from typing import List, Tuple, Union

from wlp.utils.images import pil_resize, undo_pil_resize


# Set to True if you have a GPU with less than 80GB VRAM --> Very slow inference!
enable_sequential_cpu_offload = True

# Download the LoRA file
lora_path = hf_hub_download(repo_id="Markus-Pobitzer/wlp-lora", filename="iwfe9hj8/epoch=13-step=2408.safetensors", revision="iwfe9hj8")
print(f"LoRA path: {lora_path}")

# Loads the pipeline
model_id = "Wan-AI/Wan2.1-I2V-14B-480P-Diffusers"
vae = AutoencoderKLWan.from_pretrained(model_id, subfolder="vae", torch_dtype=torch.float32)
image_encoder = CLIPVisionModel.from_pretrained(
    model_id, subfolder="image_encoder", torch_dtype=torch.float32
)
# Takes more than 100 GB of disk space
pipe = WanImageToVideoPipeline.from_pretrained(
    model_id, vae=vae, image_encoder=image_encoder, torch_dtype=torch.bfloat16
)

# Load LoRA
pipe.load_lora_weights(lora_path)
pipe.fuse_lora()

# Either offload or directly to GPU
if enable_sequential_cpu_offload:
    pipe.enable_sequential_cpu_offload()
else:
    pipe.to("cuda")


### INFERENCE ###
image = load_image(
    "https://uploads3.wikiart.org/images/claude-monet/haystacks-at-giverny.jpg"
)
og_size = image.size
height = 480
width = 832
# Resize and pad
ref_image = pil_resize(image, target_size=(width, height), pad_input=True)
prompt = "Painting process step by step."
# Uncomment when using a Notebook
# display(ref_image)

output = pipe(
    image=ref_image,
    prompt=prompt,
    height=height,
    width=width,
    num_frames=81,
    output_type="pil",
    guidance_scale=1.0,
).frames[0]
# To original image size
output = [undo_pil_resize(img, og_size) for img in output][::-1]
# Save video
export_to_video(output, "output.mp4", fps=3)
```

### Art Media Transfer
To transfer from one art media to the other use following LoRA:

```.py
lora_path = hf_hub_download(repo_id="Markus-Pobitzer/wlp-lora", filename="g9geeyct/epoch=7-step=1376.safetensors", revision="g9geeyct")
```

Make sure that you also change the prompt accordingly. The supported art medias are:
- acrylic
- colored pencils
- loomis
- pencil
- oil

The prompt has following format:
```.py
art_media = "..."
painting_desc = "..."
prompt = f"<{art_media}> Painting process step by step. {painting_desc}"
```

For acrylic, colored pencils and oil the prompt can contain color descriptions, i.e.
```
prompt = f"<acrylic> Painting process step by step. The image depicts a serene landscape with a small brown and green island in the center of a body of water, surrounded by green trees and a few boats. The sky is blue with scattered clouds, and there are birds flying in the background."
```

For the loomis and pencil art media we left the color information out during fine tuning, i.e.
```
prompt = f"<pencil> Painting process step by step. The image depicts a serene landscape with a small island in the center of a body of water, surrounded by trees and a few boats. There are scattered clouds, and birds flying in the background."
```

Note that the loomis method only works on portrait photos/paintings and otherwise seems to fall back to normal pencil sketeches.
