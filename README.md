# Week 1: AI/ML Setup, FastAPI Chatbot

A small FastAPI backend with an echo endpoint and a chatbot endpoint powered by a Hugging Face model (DialoGPT). It keeps the conversation history in memory.

## Endpoints
| Method | Path | Description |
|---|---|---|
| POST | `/echo` | Returns the message you send |
| POST | `/hf-chat` | Replies using a DialoGPT model, using earlier messages as context |
| POST | `/reset-chat` | Clears the conversation history |

Request body for `/echo` and `/hf-chat`:
```json
{ "user_message": "Hello" }
```

## Setup
```bash
pip install -r requirements.txt
cp .env.example .env     # then fill in your own keys
uvicorn app:app --reload
```
Open http://127.0.0.1:8000/docs to try the endpoints.

The first `/hf-chat` call downloads the model, so it can be slow.

## Other scripts
- `local_gen.py`: text generation with a local DistilGPT2 model
- `hf_inference.py`: calls the Hugging Face Inference API (needs `HUGGINGFACE_API_KEY` in `.env`)
- `hf_client_test.py`, `openai_chat.py`: API client experiments

## Notes
- Never commit your `.env` file. It is already in `.gitignore`.
- The chat history is stored in memory, so it resets when the server restarts.

## Tech
Python, FastAPI, Pydantic, Hugging Face Transformers, Uvicorn
