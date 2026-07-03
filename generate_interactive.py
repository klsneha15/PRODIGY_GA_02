import torch
from diffusers import StableDiffusionPipeline
import os

device = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_ID = "runwayml/stable-diffusion-v1-5"

def load_pipeline():
    dtype = torch.float16 if device == "cuda" else torch.float32
    pipe = StableDiffusionPipeline.from_pretrained(MODEL_ID, torch_dtype=dtype)
    pipe = pipe.to(device)
    if device == "cuda":
        pipe.enable_attention_slicing()
    return pipe

if __name__ == "__main__":
    os.makedirs("outputs", exist_ok=True)
    pipe = load_pipeline()

    print("Stable Diffusion Image Generator")
    print("Type 'quit' to exit\n")

    count = 1
    while True:
        prompt = input("Enter your prompt: ")
        if prompt.lower() == "quit":
            break

        image = pipe(
            prompt=prompt,
            negative_prompt="blurry, low quality, distorted",
            num_inference_steps=30,
            guidance_scale=7.5
        ).images[0]

        output_path = f"outputs/custom_{count}.png"
        image.save(output_path)
        print(f"Saved: {output_path}\n")
        count += 1
