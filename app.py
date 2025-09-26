# app.py
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import pipeline

# Create FastAPI app
app = FastAPI()

# Load the Hugging Face generator (DialoGPT-small is conversation tuned)
generator = pipeline("text-generation", model="microsoft/DialoGPT-medium")


# Conversation history stored in memory
chat_history = []

# Schema for request body
class ChatRequest(BaseModel):
    user_message: str

# -------------------------------
# Basic echo endpoint
# -------------------------------
@app.post("/echo")
async def echo(req: ChatRequest):
    return {"echo": req.user_message}

# -------------------------------
# Hugging Face chatbot endpoint
# -------------------------------
@app.post("/hf-chat")
async def hf_chat(req: ChatRequest):
    global chat_history

    chat_history.append(f"User: {req.user_message}")
    prompt = "\n".join(chat_history) + "\nBot:"

    out = generator(
        prompt,
        max_new_tokens=80,
        do_sample=True,
        temperature=0.7,
        top_p=0.9
    )

    full_text = out[0]["generated_text"]
    reply = full_text.split("Bot:")[-1].strip()

    # Keep only the first sentence if multiple are generated
    if "." in reply:
        reply = reply.split(".")[0] + "."

    chat_history.append(f"Bot: {reply}")

    return {"reply": reply}

# -------------------------------
# Reset conversation history
# -------------------------------
@app.post("/reset-chat")
async def reset_chat():
    global chat_history
    chat_history = []  # Clear history
    return {"status": "chat history reset"}
