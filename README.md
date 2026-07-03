# PRODIGY_GA_02 - Image Generation with Pre-trained Models

## Overview
This project uses a pre-trained Stable Diffusion model to generate images from 
text prompts, demonstrating text-to-image generation with diffusion models.

## Approach
- Uses Hugging Face's diffusers library with the Stable Diffusion v1.5 pipeline
- Text prompts are encoded and guided through a denoising diffusion process to 
  progressively generate an image from random noise
- Classifier-free guidance (guidance_scale) controls how closely the output follows 
  the prompt
- Negative prompts are used to steer the model away from unwanted qualities 
  (blurry, low quality, distorted)

## Project Structure
PRODIGY_GA_02/
- generate.py               (batch generation from a fixed list of prompts)
- generate_interactive.py   (type your own prompts at runtime)
- outputs/                  (generated images)
- requirements.txt
- README.md

## Setup
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

## Run (fixed prompts)
python generate.py

## Run (interactive)
python generate_interactive.py

## Sample Prompts Used
- "a majestic lion standing on a cliff at sunset, digital art, highly detailed"
- "a futuristic city skyline at night with neon lights, cyberpunk style"
- "a cozy cabin in a snowy forest, oil painting style"
- "an astronaut riding a horse on the moon, photorealistic"

## Reference
Rombach, R., Blattmann, A., Lorenz, D., Esser, P., and Ommer, B. (2022). 
High-Resolution Image Synthesis with Latent Diffusion Models. CVPR.
Model: runwayml/stable-diffusion-v1-5 via Hugging Face diffusers.
