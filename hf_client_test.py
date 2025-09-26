# hf_client_test.py
import os
from dotenv import load_dotenv
from huggingface_hub import InferenceClient

load_dotenv()
HF_TOKEN = os.getenv("HUGGINGFACE_API_KEY")
if not HF_TOKEN:
    raise SystemExit("HUGGINGFACE_API_KEY not found in .env")

# choose a model that supports text generation
client = InferenceClient(model="tiiuae/falcon-7b-instruct", token=HF_TOKEN)

prompt = "Say hello in one sentence."

# use text_generation method
reply = client.text_generation(prompt, max_new_tokens=50)

print("Prompt:", prompt)
print("Reply :", reply)
