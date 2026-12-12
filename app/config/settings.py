"""Single source of truth for configuration.

Everything the ingest pipeline and the embedding service need to agree on
lives here so the two sides cannot drift apart.
"""

import os

from dotenv import load_dotenv

load_dotenv()


# --- Database -------------------------------------------------------------
# Port 5433: the machine already runs an EnterpriseDB PostgreSQL on 5432 and
# we deliberately leave that installation alone.
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://diu:diu@localhost:5433/diu_admission",
)


# --- Embedding model ------------------------------------------------------
# BGE-M3: multilingual (100+ languages incl. Bangla), 1024 dimensions,
# symmetric (no query/passage prefix ritual to get wrong between the
# ingest side and the query side).
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")

# Written verbatim into ai_content_vectors.model_name on every row. The
# dimension is part of the model's identity: a future re-embed at a different
# width must be distinguishable from this one.
MODEL_NAME_TAG = os.getenv("MODEL_NAME_TAG", "bge-m3@1024")

EMBEDDING_DIM = 1024

# The embedding microservice both the ingest pipeline and the query side call.
EMBEDDING_SERVICE_URL = os.getenv("EMBEDDING_SERVICE_URL", "http://127.0.0.1:8001")

# "mps" uses the M1 Pro GPU. Falls back automatically if unavailable.
EMBEDDING_DEVICE = os.getenv("EMBEDDING_DEVICE", "auto")


# --- Chunking -------------------------------------------------------------
# Token counts are BGE-M3 subword tokens, measured with the model's own
# tokenizer. Bangla expands to far more subword tokens per character than
# English, so a word count or tiktoken would size Bangla chunks wrongly.
CHUNK_TARGET_TOKENS = int(os.getenv("CHUNK_TARGET_TOKENS", "300"))
CHUNK_OVERLAP_TOKENS = int(os.getenv("CHUNK_OVERLAP_TOKENS", "60"))

# BGE-M3 accepts 8192 tokens; we stay far below that on purpose. Admission
# content is short and factual, and oversized chunks dilute the embedding.
CHUNK_MAX_TOKENS = int(os.getenv("CHUNK_MAX_TOKENS", "512"))


# --- Retrieval ------------------------------------------------------------
RETRIEVAL_TOP_K = int(os.getenv("RETRIEVAL_TOP_K", "15"))
# Reciprocal Rank Fusion damping constant. 60 is the value from the original
# RRF paper and is what almost every hybrid-search implementation uses.
RRF_K = int(os.getenv("RRF_K", "60"))


# --- Generation -----------------------------------------------------------
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")

# qwen3:8b -- a genuine hybrid think/no-think reasoning model, dense (fits the
# <=10B budget), fast in Ollama, and trained on Bangla unlike the previously-
# installed milkey/Kalomaze-Qwen3-16B-A3B (HTTP 500 on any Bangla reply). Swap
# to qwen3:4b via this env var if 8B is too slow for the dev box.
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:30b-a3b-instruct-2507-q4_K_M")
#OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gpt-oss:20b")
#OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5:27b")

# The retrieved context can exceed Ollama's default 4096-token window. Keep
# room for the prompt and the configured generation budget.
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "32768"))

# Near-zero: this bot restates admission facts, it does not write prose.
OLLAMA_TEMPERATURE = float(os.getenv("OLLAMA_TEMPERATURE", "0"))

# False during this dev/test phase so the model's reasoning trace is captured
# separately (AIMessageChunk.additional_kwargs["reasoning_content"]) and shown
# in the UI -- the fastest way to judge whether an answer is actually grounded
# or the model got there by luck. It never mixes into the answer text itself;
# see get_chat_model() and app/rag/chain.py.
OLLAMA_DISABLE_THINKING = os.getenv("OLLAMA_DISABLE_THINKING", "0").lower() in ("1", "true", "yes")

# qwen3:8b at temperature=0 (greedy decoding) hit a genuine degenerate loop on
# an MSc-eligibility tangent it had no grounded answer for: it repeated the
# same Bangla clause hundreds of times instead of stopping. repeat_penalty
# makes recently-used tokens less likely, which breaks that loop; num_predict
# is the backstop that guarantees a runaway generation still terminates
# instead of hanging the stream (and the request) indefinitely.
#
# 1.3 stopped the loop but was too aggressive: Bangla words are built from
# several subword tokens, and penalizing a token a word legitimately needs
# again (a common loanword like "waiver"/"scholarship" used more than once)
# pushed the model onto a wrong token instead, producing garbled non-words.
# 1.15 is Ollama's own recommended range ceiling for this knob -- loop
# protection without corrupting word formation; num_predict is the real
# backstop for the pathological case regardless.
OLLAMA_REPEAT_PENALTY = float(os.getenv("OLLAMA_REPEAT_PENALTY", "1.15"))

# num_predict caps the reasoning trace and the answer together, since Ollama
# counts them against one generation budget. 700 cut a real answer off
# mid-sentence once the thinking trace (now shown in the UI, see
# OLLAMA_DISABLE_THINKING) ate most of the budget -- 1500 leaves enough room
# for both on a question with a longer reasoning trace.
OLLAMA_NUM_PREDICT = int(os.getenv("OLLAMA_NUM_PREDICT", "1500"))

# Chunks placed in the prompt. Defaults to the same top-k as retrieval.
GENERATION_TOP_K = int(os.getenv("GENERATION_TOP_K", "15"))

# Route program tuition/admission-fee and personal scholarship calculations
# through DIU's live calculator when enabled.
SCHOLARSHIP_LIVE_CALCULATOR = os.getenv(
    "SCHOLARSHIP_LIVE_CALCULATOR", "true"
).lower() in ("1", "true", "yes", "on")

# Tool-vs-RAG routing by a scikit-learn model (app/router) instead of keywords
# alone. Retrain with: python scripts/train_router.py
INTENT_ROUTER_ENABLED = os.getenv("INTENT_ROUTER_ENABLED", "true").lower() in ("1", "true", "yes", "on")
# p(tool) >= HIGH -> calculator, <= LOW -> RAG, in between -> keyword rules.
INTENT_ROUTER_HIGH = float(os.getenv("INTENT_ROUTER_HIGH", "0.6"))
INTENT_ROUTER_LOW = float(os.getenv("INTENT_ROUTER_LOW", "0.4"))

# The calculator's inputs are already extracted and verified in code, so the
# extra LLM round-trip that only echoes them back as a tool call is skipped.
# Set true to restore the old model tool call.
SCHOLARSHIP_TOOL_VIA_LLM = os.getenv("SCHOLARSHIP_TOOL_VIA_LLM", "false").lower() in ("1", "true", "yes", "on")

# Turns of history the client may send. Caps prompt growth.
MAX_HISTORY_TURNS = int(os.getenv("MAX_HISTORY_TURNS", "10"))

# The corpus is still scripts/seed.py, whose every figure is invented.
# Drives the warning banner on /chat.
CORPUS_IS_SYNTHETIC = os.getenv("CORPUS_IS_SYNTHETIC", "true").lower() == "true"


# --- Cycle logging --------------------------------------------------------
# One JSONL file per chat_id, one line per RAG stage. Kept out of the repo
# (see .gitignore): these are runtime traces of real questions, not source.
CHAT_LOG_DIR = os.getenv("CHAT_LOG_DIR", "logs/chats")


# --- Developer access -----------------------------------------------------
# Shared secret that unlocks the reasoning trace when reading chat history:
# developers open /chat?dev=<key> and the page sends it back as X-Dev-Key.
# There is no auth yet (see PostRepository._any_user_id), and this is not a
# substitute for it -- it only gates one read. Unset means no one gets the
# trace: an applicant reopening a chat must never see it, so the default
# fails closed rather than open.
DEV_KEY = os.getenv("DEV_KEY") or None

# X-API-Key for POST /api/n8n/chat. Unset = endpoint closed (401).
N8N_API_KEY = os.getenv("N8N_API_KEY") or None

# 32-character key per chat page: /chat/<page>/<key>. Without it the page name
# alone (/chat/dev) is guessable. A page whose key is unset stays closed.
# Generate one with: python -c "import secrets; print(secrets.token_hex(16))"
PAGE_KEYS = {
    page: key
    for page in ("student", "employee", "dev")
    if (key := os.getenv(f"{page.upper()}_PAGE_KEY"))
}
