import torch
from diffusers import StableDiffusionPipeline
import os

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

MODEL_ID = "runwayml/stable-diffusion-v1-5"

def load_pipeline():
    dtype = torch.float16 if device == "cuda" else torch.float32
    pipe = StableDiffusionPipeline.from_pretrained(MODEL_ID, torch_dtype=dtype)
    pipe = pipe.to(device)
    if device == "cuda":
        pipe.enable_attention_slicing()  # reduces memory usage
    return pipe

def generate_image(pipe, prompt, output_path, negative_prompt=None,
                    num_inference_steps=30, guidance_scale=7.5, seed=None):
    generator = None
    if seed is not None:
        generator = torch.Generator(device=device).manual_seed(seed)

    image = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        generator=generator
    ).images[0]

    image.save(output_path)
    print(f"Saved: {output_path}")
    return image


if __name__ == "__main__":
    os.makedirs("outputs", exist_ok=True)
    pipe = load_pipeline()

    prompts = [
        "a majestic lion standing on a cliff at sunset, digital art, highly detailed",
        "a futuristic city skyline at night with neon lights, cyberpunk style",
        "a cozy cabin in a snowy forest, oil painting style",
        "an astronaut riding a horse on the moon, photorealistic"
    ]

    for i, prompt in enumerate(prompts):
        generate_image(
            pipe,
            prompt=prompt,
            output_path=f"outputs/image_{i+1}.png",
            negative_prompt="blurry, low quality, distorted",
            num_inference_steps=30,
            guidance_scale=7.5,
            seed=42
        )
