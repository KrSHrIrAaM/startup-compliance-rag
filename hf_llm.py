import os
import requests
from dotenv import load_dotenv

load_dotenv()

HF_TOKEN = os.getenv("HF_TOKEN")
HF_CHAT_MODEL = os.getenv("HF_CHAT_MODEL", "mistralai/Mistral-7B-Instruct-v0.2:featherless-ai")

API_URL = "https://router.huggingface.co/v1/chat/completions"

def generate_llm_answer(prompt: str) -> str:
    """
    Calls Hugging Face router chat-completions endpoint with the given prompt.
    The prompt should already contain your RAG context + instructions.
    """
    if not HF_TOKEN:
        return "❌ HF_TOKEN missing in .env"
    if not HF_CHAT_MODEL:
        return "❌ HF_CHAT_MODEL missing in .env"

    headers = {
        "Authorization": f"Bearer {HF_TOKEN}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": HF_CHAT_MODEL,
        "messages": [
            # If you prefer, add a system message. For RAG, the prompt already includes instructions,
            # so a single user message is usually enough.
            # {"role": "system", "content": "You are a compliance assistant..."},
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.2,
        "max_tokens": 500,   # adjust as you like
    }

    try:
        resp = requests.post(API_URL, headers=headers, json=payload, timeout=90)
        resp.raise_for_status()
        data = resp.json()

        # Expected shape: {"choices":[{"message":{"role":"assistant","content":"..."}, ...}]}
        return (
            data.get("choices", [{}])[0]
                .get("message", {})
                .get("content", "❌ Empty response from model.")
        )

    except requests.HTTPError as e:
        # Helpful debug text if model name is wrong or token lacks access
        return f"❌ HF API HTTPError: {e} — {getattr(e.response, 'text', '')}"
    except Exception as e:
        return f"❌ HF API Error: {e}"
