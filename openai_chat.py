# openai_chat.py
import os
from dotenv import load_dotenv
from openai import OpenAI

# load .env so we get the key
load_dotenv()

# make sure key exists
if not os.getenv("OPENAI_API_KEY"):
    raise SystemExit("OPENAI_API_KEY not found in .env")

# create client
client = OpenAI()

def chat_with_system_user(system_text: str, user_text: str, model="gpt-3.5-turbo"):
    # send system + user messages
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_text},
            {"role": "user", "content": user_text},
        ],
        max_tokens=100,
    )
    # extract reply text
    return response.choices[0].message["content"]

if __name__ == "__main__":
    system = "You are a friendly assistant."
    user = "Say hello in one sentence."
    reply = chat_with_system_user(system, user)
    print("Model reply:", reply)

