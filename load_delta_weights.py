import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_ID = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16)

delta = torch.load("trained_chess_delta_weights.pt", map_location="cpu")
missing, unexpected = model.load_state_dict(delta, strict=False)
print("Loaded trained delta weights! Updated keys:", len(delta))
model.eval()
