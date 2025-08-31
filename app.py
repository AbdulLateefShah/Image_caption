import os
import warnings

# ================================
# CRITICAL: Add this BEFORE any other imports
# ================================
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Eliminates TensorFlow warnings
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'  # Fixes the oneDNN warning you see

# Set up TensorFlow logging
import tensorflow as tf
tf.get_logger().setLevel('ERROR')

# Now your regular imports
import torch
from transformers import (
    BlipProcessor, BlipForConditionalGeneration,
    pipeline, logging
)
from PIL import Image
import gradio as gr

# Suppress transformers warnings
logging.set_verbosity_error()
# -------------------------------
# STEP 1: Device & Cache Setup
# -------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device set to: {device}")

CACHE_DIR = "./models"
os.environ['TRANSFORMERS_CACHE'] = CACHE_DIR
os.environ['HF_HOME'] = CACHE_DIR

def get_pipeline(task, model_id, local_name, **kwargs):
    """Load pipeline without passing cache_dir to avoid error"""
    return pipeline(task, model=model_id, **kwargs)

# -------------------------------
# STEP 2: Load Models
# -------------------------------
# Custom BLIP model for advanced captioning
blip_model_name = "Salesforce/blip-image-captioning-base"
processor = BlipProcessor.from_pretrained(blip_model_name, use_fast=False)
blip_model = BlipForConditionalGeneration.from_pretrained(blip_model_name).to(device)
blip_model.eval()

# Pipelines
captioner = get_pipeline("image-to-text", "Salesforce/blip-image-captioning-base", "blip-image-captioning-base")
vqa = get_pipeline("visual-question-answering", "Salesforce/blip-vqa-base", "blip-vqa-base")
math_solver = get_pipeline("text2text-generation", "google/flan-t5-small", "flan-t5-small")
code_assistant = get_pipeline("text-generation", "Salesforce/codegen-350M-mono", "codegen-350M-mono")

# -------------------------------
# STEP 3: Functions
# -------------------------------
# Custom BLIP caption generator
def generate_caption(img, max_length=64, min_length=16, num_beams=5, do_sample=False):
    if img is None:
        return "Please upload an image first"
    image = img.convert("RGB")
    inputs = processor(images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        output_ids = blip_model.generate(
            **inputs,
            max_length=int(max_length),
            min_length=int(min_length),
            num_beams=int(num_beams),
            length_penalty=1.0,
            no_repeat_ngram_size=3,
            early_stopping=True,
            do_sample=bool(do_sample),
            top_k=50,
            top_p=0.95
        )
    return processor.decode(output_ids[0], skip_special_tokens=True)

# Pipeline-based caption (simpler, default)
def caption_image(img):
    if img is None:
        return "Please upload an image first"
    try:
        return captioner(img)[0]['generated_text']
    except Exception as e:
        return f"⚠️ Error generating caption: {str(e)}"

def answer_image_question(img, question):
    if img is None:
        return "Please upload an image first"
    if not question.strip():
        return "Please type a question about the image"
    try:
        return vqa({"image": img, "question": question})[0]['answer']
    except Exception as e:
        return f"⚠️ Error answering question: {str(e)}"

def solve_math(problem):
    if not problem.strip():
        return "Please enter a math problem"
    try:
        prompt = f"Solve this math problem step by step:\n{problem}"
        return math_solver(prompt, max_new_tokens=256)[0]['generated_text']
    except Exception as e:
        return f"⚠️ Error solving math: {str(e)}"

def assist_code(task):
    if not task.strip():
        return "Please enter a coding task"
    try:
        prompt = f"Write clean Python code for the following task:\n{task}\n\nCode:"
        result = code_assistant(
            prompt,
            do_sample=False,
            temperature=0.2,
            max_new_tokens=256,
            truncation=True
        )[0]['generated_text']
        cleaned = result.replace(prompt, "").strip()
        return cleaned if len(cleaned) < 2000 else cleaned[:2000] + "\n\n⚠️ Output truncated..."
    except Exception as e:
        return f"⚠️ Error generating code: {str(e)}"

# -------------------------------
# STEP 4: Gradio UI
# -------------------------------
with gr.Blocks() as app:
    gr.Markdown("# 🖼️📐💻 Multi-Tool AI App (Offline, Cached)")

    with gr.Tab("Image Captioning"):
        img_in = gr.Image(type="pil", label="Upload an Image")

        # Simple pipeline caption
        btn_caption1 = gr.Button("Generate Caption (Pipeline)")
        caption_out1 = gr.Textbox(label="Caption Output (Pipeline)")
        btn_caption1.click(caption_image, inputs=img_in, outputs=caption_out1)

        # Custom BLIP caption
        with gr.Accordion("Advanced BLIP Settings", open=False):
            max_len = gr.Slider(16, 128, value=64, step=4, label="Max Length")
            min_len = gr.Slider(4, 32, value=16, step=2, label="Min Length")
            num_beams = gr.Slider(1, 10, value=5, step=1, label="Beam Search (num_beams)")
            do_sample = gr.Checkbox(label="Enable Sampling", value=False)

        btn_caption2 = gr.Button("Generate Caption (Custom BLIP)")
        caption_out2 = gr.Textbox(label="Caption Output (Custom BLIP)")
        btn_caption2.click(
            generate_caption,
            inputs=[img_in, max_len, min_len, num_beams, do_sample],
            outputs=caption_out2
        )

    with gr.Tab("Image QnA"):
        img_qna = gr.Image(type="pil", label="Upload an Image")
        question_in = gr.Textbox(label="Ask a question about the image")
        btn_qa = gr.Button("Get Answer")
        answer_out = gr.Textbox(label="Answer")
        btn_qa.click(answer_image_question, inputs=[img_qna, question_in], outputs=answer_out)

    with gr.Tab("Math Solver"):
        math_in = gr.Textbox(label="Enter Math Problem")
        btn_math = gr.Button("Solve Problem")
        math_out = gr.Textbox(label="Solution")
        btn_math.click(solve_math, inputs=math_in, outputs=math_out)

    with gr.Tab("Code Assistant"):
        code_in = gr.Textbox(label="Enter coding task or paste code to debug", lines=6)
        btn_code = gr.Button("Generate / Debug Code")
        code_out = gr.Textbox(label="Code Output", lines=12)
        btn_code.click(assist_code, inputs=code_in, outputs=code_out)

app.launch()
