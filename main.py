import torch
from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image
import warnings

warnings.filterwarnings('ignore')

device = torch.device("cpu")  # or "cuda" if you want to use GPU

model_name = "Salesforce/blip-image-captioning-base"

# Load model and processor
processor = BlipProcessor.from_pretrained(model_name, use_fast=True)
model = BlipForConditionalGeneration.from_pretrained(model_name).to(device)
model.eval()

def generate_caption(image_path, max_length=64, min_length=16, num_beams=8):
    image = Image.open(image_path).convert("RGB")
    inputs = processor(images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_length=max_length,
            min_length=min_length,
            num_beams=num_beams,
            length_penalty=2.0,
            no_repeat_ngram_size=3,
            early_stopping=True,
            do_sample=True,
            top_k=50,
            top_p=0.95,
        )
    return processor.decode(output_ids[0], skip_special_tokens=True)

# Generate caption for a single image
image_path = "test4.jpg"  # Change this to your image path
caption = generate_caption(image_path)
print(f"Caption: {caption}")
