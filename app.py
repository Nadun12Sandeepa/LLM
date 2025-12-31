import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import gradio as gr

# ----------------------------------------------------
# Base & LoRA paths
# ----------------------------------------------------
base_model_id = "NousResearch/Llama-2-7b-chat-hf"  # LLaMA base
lora_model_path = "./trained_lora_model"            # Your LoRA adapter folder

# ----------------------------------------------------
# Device setup
# ----------------------------------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🚀 Using device: {device}")

# ----------------------------------------------------
# Load tokenizer
# ----------------------------------------------------
print("🔡 Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(base_model_id)
tokenizer.pad_token = tokenizer.eos_token

# ----------------------------------------------------
# Load base model
# ----------------------------------------------------
print("🔄 Loading base model...")
base_model = AutoModelForCausalLM.from_pretrained(
    base_model_id,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    device_map="auto"
)

# ----------------------------------------------------
# Load and merge LoRA adapter
# ----------------------------------------------------
print("🧩 Loading LoRA adapter...")
model = PeftModel.from_pretrained(base_model, lora_model_path)

print("⚙️ Merging LoRA weights into base model...")
merged_model = model.merge_and_unload().to(device)

# ----------------------------------------------------
# Classification function
# ----------------------------------------------------
def classify_message(message):
    prompt = f"""Classify the following message into one of three categories:
    (safe, suspicious, or high risk).

    Message: "{message}"
    Category:"""

    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = merged_model.generate(
            **inputs,
            max_new_tokens=50,
            temperature=0.3,
            top_p=0.9,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    result = tokenizer.decode(outputs[0], skip_special_tokens=True)
    for label in ["safe", "suspicious", "high risk"]:
        if label in result.lower():
            return label
    return "unknown"

# ----------------------------------------------------
# Gradio Interface
# ----------------------------------------------------
demo = gr.Interface(
    fn=classify_message,
    inputs=gr.Textbox(label="Enter message to classify"),
    outputs=gr.Label(label="Predicted Risk"),
    title="🔍 Message Risk Classifier (LLaMA-2 + LoRA)",
    description="This app classifies text messages as safe, suspicious, or high risk."
)

if __name__ == "__main__":
    demo.launch()
