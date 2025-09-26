# hf_inference.py
import os
import requests
from dotenv import load_dotenv

# load .env to get the Hugging Face token
load_dotenv()
HF_TOKEN = os.getenv("HUGGINGFACE_API_KEY")
if not HF_TOKEN:
    raise SystemExit("HUGGINGFACE_API_KEY not found in .env")

# model to use (small + free model)
MODEL = "tiiuae/falcon-7b-instruct"
API_URL = f"https://api-inference.huggingface.co/models/{MODEL}"
HEADERS = {"Authorization": f"Bearer {HF_TOKEN}"}

def generate(prompt: str, max_new_tokens: int = 40):
    payload = {
        "inputs": prompt,
        "parameters": {"max_new_tokens": max_new_tokens}
    }
    response = requests.post(API_URL, headers=HEADERS, json=payload)
    response.raise_for_status()
    data = response.json()
    # Hugging Face returns a list with 'generated_text'
    return data[0]["generated_text"]

if __name__ == "__main__":
    prompt = "Say hello in one sentence:"
    print("Prompt:", prompt)
    print("Reply :", generate(prompt))
