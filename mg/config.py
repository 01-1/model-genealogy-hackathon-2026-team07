"""Static configuration: teachers, their API slugs, student base models, capabilities."""

CAPABILITIES = ("reasoning", "math", "IF", "agentic")

# teacher id -> OpenRouter slug (None = not available on OpenRouter as of 2026-12-05)
TEACHER_SLUGS = {
    "large": "mistralai/mistral-large-4-0",
    "large3": "mistralai/mistral-large-2512",
    "maverick": "meta-llama/llama-4-maverick",
    "nemotron": "nvidia/nemotron-3-ultra-550b-a55b",
    "beam": "reflection/beam-1.0-501b-a23b",
    "inkling": "thinkingmachines/inkling-2-small",
    "muse": "meta/muse-spark-open",
    "ergo": "amazon/ergo-1.0",
    "llama405": None,  # only 70B/8B listed on OpenRouter; 405B needs another route
}
TEACHERS = tuple(TEACHER_SLUGS)

# student family -> HF base checkpoint (instruct), chosen by matching config.json
# (hidden size / layers). Apertus v1.5 and Llama are gated: need HF_TOKEN on the node.
BASE_MODELS = {
    "gemma4-L": "google/gemma-4-31B-it",       # 5376 hidden, 60 layers
    "gemma4-M": "google/gemma-4-12B-it",       # 3840 hidden, 48 layers
    "gptoss-20b": "openai/gpt-oss-20b",        # 2880 hidden, 24 layers
    "apertus-8b": "swiss-ai/Apertus-v1.5-8B",  # 4096 hidden, 32 layers (gated; verify)
    "llama70b": "meta-llama/Llama-3.3-70B-Instruct",  # weights-only students: 8192 hidden, vocab 128256 (guess)
}
