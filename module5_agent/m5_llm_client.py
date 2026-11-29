import os
import json


def _load_dotenv() -> None:
    """Load key=value pairs from a local .env file without overriding existing env vars."""
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env_path = os.path.join(repo_root, ".env")
    if not os.path.isfile(env_path):
        return
    try:
        with open(env_path, "r", encoding="utf-8") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, val = line.split("=", 1)
                key = key.strip()
                val = val.strip().strip('"').strip("'")
                if key:
                    os.environ.setdefault(key, val)
    except OSError:
        pass


_load_dotenv()

# ── Config ────────────────────────────────────────────────────

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq")   # default groq kar diya
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
LLM_API_KEY  = GROQ_API_KEY or os.getenv("LLM_API_KEY")
LLM_MODEL    = os.getenv("LLM_MODEL",    "llama-3.1-8b-instant")  # groq model


# ── Unified call interface (same structure) ───────────────────

def llm_call(system_prompt: str, user_prompt: str, max_tokens: int = 800) -> str:
    """
    Single function to call Groq LLM.
    """
    return _call_groq(system_prompt, user_prompt, max_tokens)


# ── Groq implementation ───────────────────────────────────────

def _get_groq_client():
    """Initialize and return a Groq client using GROQ_API_KEY from the environment."""
    try:
        from groq import Groq
    except ImportError:
        raise ImportError("Install groq: pip install groq")

    api_key = os.getenv("GROQ_API_KEY") or os.getenv("LLM_API_KEY")
    if not api_key or not api_key.strip():
        msg = (
            "Groq API key is missing. Please set the GROQ_API_KEY environment variable "
            "(for example in your shell or a local .env file; see .env.example) before calling the LLM."
        )
        print(f"Error: {msg}")
        raise ValueError(msg)

    return Groq(api_key=api_key.strip())


def _call_groq(system_prompt: str, user_prompt: str, max_tokens: int) -> str:
    client = _get_groq_client()

    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_prompt},
        ],
        max_tokens=max_tokens,
        temperature=0.7,
    )

    return response.choices[0].message.content.strip()


# ── Placeholder (same rakha for safety) ───────────────────────

def _call_placeholder(system_prompt: str, user_prompt: str) -> str:
    cluster_id = "unknown"
    for word in user_prompt.split():
        if word.isdigit():
            cluster_id = word
            break

    return json.dumps({
        "persona_name":    f"Cluster {cluster_id} Shopper",
        "age_range":       "25-40",
        "shopping_style":  "Placeholder — connect LLM API to generate real persona",
        "top_interests":   ["Accessories", "Clothing", "Bags"],
        "purchase_intent": "medium",
        "nudge_strategy":  "Highlight trending items and limited-time offers",
    }, indent=2)