import torch, tomesd
from diffusers import StableDiffusionPipeline
import time
pipe = StableDiffusionPipeline.from_pretrained("runwayml/stable-diffusion-v1-5", torch_dtype=torch.float16).to("cuda")

# Apply ToMe with a 50% merging ratio
# tomesd.apply_patch(pipe, ratio=0.5) # Can also use pipe.unet in place of pipe here

start = time.time()
for i in range(100):
    print(i)
    image = pipe("a photo of an astronaut riding a horse on mars").images[0]
    image.save(f"astronaut_{i}.png")
end = time.time()
print("time taken:", end - start)
# 35928
# 35935