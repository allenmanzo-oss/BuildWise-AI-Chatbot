# BuildWise-AI-Chatbot
BuildWise: A Web-Based AI Chatbot for PC Build and Laptop Recommendation
# =========================
# BuildWise - Install deps
# =========================
!pip -q install -U gradio transformers accelerate bitsandbytes \
  sentence-transformers faiss-cpu scikit-learn
from google.colab import drive
drive.mount("/content/drive")

import os
BASE_DIR = "/content/drive/MyDrive/buildwise"  # change if you want
os.makedirs(BASE_DIR, exist_ok=True)

DB_PATH = os.path.join(BASE_DIR, "buildwise.db")
KB_PATH = os.path.join(BASE_DIR, "knowledge_base.json")
FAISS_INDEX_PATH = os.path.join(BASE_DIR, "kb.index")
DOCS_PATH = os.path.join(BASE_DIR, "kb_docs.pkl")
import json

starter_kb = [
  {
    "title": "Laptop buying checklist (PH)",
    "text": (
      "Ask first: budget (PHP), main use (school/office, gaming, editing), portability, battery needs.\n"
      "CPU: for office/school, modern i5/Ryzen 5 class is good; for editing, prioritize higher cores.\n"
      "RAM: 16GB is the practical minimum for smooth multitasking.\n"
      "Storage: NVMe SSD recommended; 512GB is a good baseline.\n"
      "Display: prefer IPS, 1080p; for creators, consider color coverage if available.\n"
      "Warranty/after-sales matters a lot; check service center availability."
    )
  },
  {
    "title": "PC build basics: what matters most",
    "text": (
      "Gaming: GPU matters most, then CPU, then RAM.\n"
      "Editing/production: CPU cores, RAM, and SSD speed matter; GPU helps for certain workloads.\n"
      "Always match PSU quality to GPU; avoid generic PSUs.\n"
      "Use dual-channel RAM (2 sticks) when possible.\n"
      "Check motherboard socket + RAM type + case size compatibility."
    )
  },
  {
    "title": "Budget build templates (examples, not live prices)",
    "text": (
      "Entry eSports 25k–35k PHP: budget CPU + 16GB RAM + 500GB NVMe + entry GPU.\n"
      "Balanced 40k–60k PHP: stronger GPU, 16–32GB RAM, 1TB NVMe, quality PSU.\n"
      "Creator 50k–80k PHP: CPU with more cores, 32GB RAM, 1TB+ NVMe, GPU based on workload.\n"
      "Note: prices change weekly; treat this as a starting point and verify store pricing."
    )
  },
  {
    "title": "Common compatibility checks",
    "text": (
      "CPU socket must match motherboard socket.\n"
      "RAM type must match board (DDR4 vs DDR5) and speed support.\n"
      "GPU length must fit the case; PSU wattage + connectors must match GPU.\n"
      "Cooler height must fit the case; motherboard VRM quality matters for higher CPUs."
    )
  },
  {
    "title": "Troubleshooting: PC won’t boot",
    "text": (
      "Check: power cable, PSU switch, front-panel connectors.\n"
      "Reseat RAM (try 1 stick), reseat GPU, check CPU power (EPS) connector.\n"
      "Look at motherboard debug LEDs/beeps if available.\n"
      "Clear CMOS and try minimal boot: CPU + 1 RAM + (iGPU if available)."
    )
  }
]

# Write KB only if it doesn't exist yet (so you don't overwrite edits)
import os
if not os.path.exists(KB_PATH):
    with open(KB_PATH, "w", encoding="utf-8") as f:
        json.dump(starter_kb, f, ensure_ascii=False, indent=2)

print("KB ready at:", KB_PATH)
import pickle
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

# Load KB docs
with open(KB_PATH, "r", encoding="utf-8") as f:
    kb_docs = json.load(f)

# Combine title + text for embedding
corpus_texts = [f"{d['title']}\n{d['text']}" for d in kb_docs]

# Embedding model (fast + light)
embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# Create normalized embeddings so we can use Inner Product as cosine similarity
emb = embedder.encode(
    corpus_texts,
    normalize_embeddings=True,
    show_progress_bar=True
).astype("float32")

dim = emb.shape[1]
index = faiss.IndexFlatIP(dim)  # cosine sim if vectors are normalized
index.add(emb)

# Save index + docs
faiss.write_index(index, FAISS_INDEX_PATH)
with open(DOCS_PATH, "wb") as f:
    pickle.dump(kb_docs, f)

print("FAISS index saved:", FAISS_INDEX_PATH)
print("Docs saved:", DOCS_PATH)
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

MODEL_ID = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto"
)

model.eval()
print("Model loaded:", MODEL_ID)
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Tiny training set (expand this over time with your own data!)
train_texts = [
    "build a pc for 40k pesos", "recommend gpu and cpu combo", "pc parts compatibility",
    "laptop for school and gaming", "best laptop under 35k", "which laptop cpu is better",
    "pc won't boot black screen", "no display after installing ram", "blue screen fix",
    "hello", "how are you", "what can you do"
]
train_labels = [
    "pc_build", "pc_build", "pc_build",
    "laptop_buy", "laptop_buy", "laptop_buy",
    "troubleshoot", "troubleshoot", "troubleshoot",
    "general", "general", "general"
]

intent_clf = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1,2))),
    ("lr", LogisticRegression(max_iter=1000))
])
intent_clf.fit(train_texts, train_labels)

def detect_intent(user_text: str) -> str:
    """Return one of: pc_build, laptop_buy, troubleshoot, general."""
    return intent_clf.predict([user_text])[0]
    import sqlite3
from datetime import datetime

def db_connect():
    return sqlite3.connect(DB_PATH, check_same_thread=False)

def init_db():
    con = db_connect()
    cur = con.cursor()
    cur.execute("""
    CREATE TABLE IF NOT EXISTS chats (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      title TEXT NOT NULL,
      created_at TEXT NOT NULL
    )
    """)
    cur.execute("""
    CREATE TABLE IF NOT EXISTS messages (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      chat_id INTEGER NOT NULL,
      role TEXT NOT NULL,      -- 'user' or 'assistant'
      content TEXT NOT NULL,
      created_at TEXT NOT NULL,
      FOREIGN KEY(chat_id) REFERENCES chats(id)
    )
    """)
    con.commit()
    con.close()

def create_chat(title="New chat"):
    con = db_connect()
    cur = con.cursor()
    cur.execute("INSERT INTO chats(title, created_at) VALUES (?, ?)",
                (title, datetime.utcnow().isoformat()))
    chat_id = cur.lastrowid
    con.commit()
    con.close()
    return chat_id

def list_chats():
    con = db_connect()
    cur = con.cursor()
    cur.execute("SELECT id, title FROM chats ORDER BY id DESC")
    rows = cur.fetchall()
    con.close()
    return rows  # [(id, title), ...]

def save_message(chat_id: int, role: str, content: str):
    con = db_connect()
    cur = con.cursor()
    cur.execute(
        "INSERT INTO messages(chat_id, role, content, created_at) VALUES (?, ?, ?, ?)",
        (chat_id, role, content, datetime.utcnow().isoformat())
    )
    con.commit()
    con.close()

def load_messages(chat_id: int):
    con = db_connect()
    cur = con.cursor()
    cur.execute("""
      SELECT role, content FROM messages
      WHERE chat_id=?
      ORDER BY id ASC
    """, (chat_id,))
    rows = cur.fetchall()
    con.close()
    return rows  # [('user','...'), ('assistant','...'), ...]

def messages_to_pairs(rows):
    """Convert [('user','x'),('assistant','y'),...] to Gradio Chatbot pairs [[x,y],...]"""
    pairs = []
    pending_user = None
    for role, content in rows:
        if role == "user":
            # If user sends multiple times without assistant, keep last one as pending
            if pending_user is not None:
                pairs.append([pending_user, ""])
            pending_user = content
        else:
            if pending_user is None:
                pairs.append(["", content])
            else:
                pairs.append([pending_user, content])
                pending_user = None
    if pending_user is not None:
        pairs.append([pending_user, ""])
    return pairs

init_db()

# Create first chat if DB is empty
if len(list_chats()) == 0:
    _cid = create_chat("Welcome to BuildWise")
    save_message(_cid, "assistant",
                 "Hi! I'm BuildWise. Tell me your budget in PHP and what you'll use it for (gaming/school/editing).")
print("DB ready:", DB_PATH)
import pickle
import faiss
import numpy as np

# Load saved FAISS + docs (from Step 4)
index = faiss.read_index(FAISS_INDEX_PATH)
with open(DOCS_PATH, "rb") as f:
    kb_docs = pickle.load(f)

def retrieve_context(query: str, top_k: int = 4) -> str:
    """Retrieve top-k relevant KB docs for the query and return as a single context string."""
    q_emb = embedder.encode([query], normalize_embeddings=True).astype("float32")
    scores, ids = index.search(q_emb, top_k)

    chunks = []
    for i in ids[0]:
        if i == -1:
            continue
        d = kb_docs[i]
        chunks.append(f"### {d['title']}\n{d['text']}")
    return "\n\n".join(chunks).strip()

def build_system_prompt(intent: str) -> str:
    """System prompt changes slightly based on detected intent."""
    base = (
        "You are BuildWise, an intelligent PC build and laptop buyer assistant for users in the Philippines.\n"
        "Be practical, ask short follow-up questions when needed, and give step-by-step recommendations.\n"
        "Avoid pretending you checked live store prices; if price is needed, say prices vary and provide ranges.\n"
        "When recommending parts, always mention compatibility checks.\n"
    )
    if intent == "pc_build":
        return base + "Focus on PC part selection, upgrade paths, and compatibility.\n"
    if intent == "laptop_buy":
        return base + "Focus on laptop CPU/GPU tiers, RAM/SSD, display, battery, and warranty.\n"
    if intent == "troubleshoot":
        return base + "Focus on safe troubleshooting steps and what to check first.\n"
    return base + "Handle general questions, but steer back to PC/laptop buying help.\n"

def pairs_to_messages(pairs, max_turns: int = 6):
    """
    Convert Gradio pairs [[u,a],...] into chat messages for the model.
    Keep only the last max_turns to reduce token use.
    """
    trimmed = pairs[-max_turns:] if len(pairs) > max_turns else pairs
    msgs = []
    for u, a in trimmed:
        if u:
            msgs.append({"role": "user", "content": u})
        if a:
            msgs.append({"role": "assistant", "content": a})
    return msgs

@torch.inference_mode()
def llm_answer(system_prompt: str, history_pairs, user_text: str, context: str) -> str:
    """
    Generate assistant text using:
    - system prompt (persona)
    - short chat history
    - retrieved context (KB)
    """
    # Build messages
    messages = [{"role": "system", "content": system_prompt}]
    messages += pairs_to_messages(history_pairs, max_turns=6)

    # Put retrieved context inside the user message so the model can cite it
    user_with_context = (
        f"Use the following reference notes to answer.\n\n"
        f"{context}\n\n"
        f"User question: {user_text}\n\n"
        f"Answer as BuildWise."
    )
    messages.append({"role": "user", "content": user_with_context})

    # Use chat template if available
    try:
        prompt_ids = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt"
        ).to(model.device)
    except Exception:
        # Fallback: simple concatenation if template isn't available
        joined = system_prompt + "\n\n"
        for m in messages[1:]:
            joined += f"{m['role'].upper()}: {m['content']}\n"
        joined += "ASSISTANT:"
        prompt_ids = tokenizer(joined, return_tensors="pt").input_ids.to(model.device)

    out = model.generate(
        prompt_ids,
        max_new_tokens=300,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        repetition_penalty=1.1
    )

    gen = out[0][prompt_ids.shape[-1]:]
    text = tokenizer.decode(gen, skip_special_tokens=True).strip()
    return text
    import gradio as gr
import sqlite3, re, json, ast

# =========================
# BuildWise UI (Responsive + Clean outputs + Mojibake repair)
# FULL replacement
# =========================

WELCOME_MSG = (
    "Hi! I’m BuildWise 👋\n\n"
    "Tell me:\n"
    "• **Budget (₱)**\n"
    "• **Use case** (gaming / school / editing)\n"
    "• If **laptop**: screen size + portability\n"
    "• If **PC**: games + target FPS/resolution\n"
)

# ---------- DB ----------
def _conn():
    return sqlite3.connect(DB_PATH, check_same_thread=False)

def delete_chat_db(chat_id: int):
    con = _conn()
    cur = con.cursor()
    cur.execute("DELETE FROM messages WHERE chat_id=?", (chat_id,))
    cur.execute("DELETE FROM chats WHERE id=?", (chat_id,))
    con.commit()
    con.close()

# ---------- Text cleaning helpers ----------
def _decode_escapes(s: str) -> str:
    # Decode ONLY if string contains explicit escapes like \u2019
    if "\\u" in s or "\\x" in s or "\\n" in s:
        try:
            return s.encode("utf-8").decode("unicode_escape")
        except Exception:
            return s
    return s

def _repair_mojibake(s: str) -> str:
    """
    Fix 'Iâm', 'â‚±', 'ð' etc by attempting latin1->utf8 repair
    ONLY when we detect typical mojibake bytes.
    """
    if ("â" in s) or ("ð" in s) or ("Â" in s):
        try:
            repaired = s.encode("latin1", errors="ignore").decode("utf-8", errors="ignore")
            # Keep repaired if it looks better (fewer mojibake markers)
            bad_before = sum(s.count(ch) for ch in ["â", "ð", "Â"])
            bad_after  = sum(repaired.count(ch) for ch in ["â", "ð", "Â"])
            if bad_after < bad_before and repaired.strip():
                s = repaired
        except Exception:
            pass

    # Extra direct fixes (common currency and spacing artifacts)
    s = (s.replace("â‚±", "₱")
           .replace("Â₱", "₱")
           .replace("Â", ""))

    return s

def _unwrap_rich_obj(obj):
    if obj is None:
        return ""
    if isinstance(obj, str):
        return obj.strip()
    if isinstance(obj, dict):
        if "text" in obj:
            return str(obj["text"]).strip()
        return str(obj).strip()
    if isinstance(obj, list):
        parts = []
        for item in obj:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            else:
                parts.append(str(item))
        parts = [p.strip() for p in parts if str(p).strip()]
        return "\n".join(parts).strip()
    return str(obj).strip()

def unwrap_any(x):
    """
    Returns clean text for:
    - [{"text":"...","type":"text"}, ...]
    - "[{'text': '...','type':'text'}]"
    - {"text":"...","type":"text"}
    - or strings containing many text blocks
    """
    if x is None:
        return ""
    if isinstance(x, (list, dict)):
        return _unwrap_rich_obj(x)

    s = str(x).strip()

    # Try JSON then python literal
    if (s.startswith("[") or s.startswith("{")) and ("text" in s):
        try:
            obj = json.loads(s)
            out = _unwrap_rich_obj(obj)
            if out:
                return out
        except Exception:
            pass
        try:
            obj = ast.literal_eval(s)
            out = _unwrap_rich_obj(obj)
            if out:
                return out
        except Exception:
            pass

    # Regex extract ALL text fields if parsing fails
    hits_json = re.findall(r'"text"\s*:\s*"((?:\\.|[^"])*)"', s, flags=re.DOTALL)
    hits_py   = re.findall(r"'text'\s*:\s*'((?:\\.|[^'])*)'", s, flags=re.DOTALL)

    hits = []
    for h in (hits_json + hits_py):
        h = _decode_escapes(h).strip()
        if h:
            hits.append(h)

    if hits:
        return "\n".join(hits).strip()

    return s

def clean_text(x):
    s = unwrap_any(x)

    # Repair encoding glitches FIRST
    s = _repair_mojibake(s)

    # Remove common junk prefixes (even mid-string)
    s = re.sub(r"^\s*text\s*:\s*", "", s, flags=re.IGNORECASE).strip()

    # Cut off role-leaks anywhere (not only newline)
    # e.g. "... Thank you. ASSISTANT: [{" or "USER: ..."
    for marker in ["ASSISTANT:", "Assistant:", "USER:", "User:"]:
        if marker in s:
            s = s.split(marker, 1)[0].strip()

    # Also remove markdown style role headers
    for marker in ["### Assistant", "### User"]:
        if marker in s:
            s = s.split(marker, 1)[0].strip()

    # Remove trailing leftover brackets if any
    s = s.rstrip()
    s = re.sub(r"\s*\[\s*\{\s*$", "", s).strip()

    return s if s else "Sorry — can you share your budget and use case?"

# ---------- Cleanup old DB assistant messages ----------
def cleanup_db_assistant_messages():
    con = _conn()
    cur = con.cursor()
    cur.execute("SELECT id, role, content FROM messages")
    rows = cur.fetchall()
    updated = 0
    for mid, role, content in rows:
        if role == "assistant" and content:
            new_content = clean_text(content)
            if new_content != content:
                cur.execute("UPDATE messages SET content=? WHERE id=?", (new_content, mid))
                updated += 1
    con.commit()
    con.close()
    print("DB cleanup updated:", updated)

cleanup_db_assistant_messages()

# ---------- Sidebar helpers ----------
def format_chat_choice(chat_id: int, title: str) -> str:
    return f"{chat_id} • {title}"

def get_chat_choices():
    rows = list_chats()
    return [format_chat_choice(cid, title) for cid, title in rows]

def parse_chat_id(choice: str) -> int:
    return int(choice.split("•")[0].strip())

# ---------- DB rows <-> Gradio messages ----------
def rows_to_gradio_messages(rows):
    msgs = []
    for role, content in rows:
        if role == "assistant":
            content = clean_text(content)
        msgs.append({"role": role, "content": content})
    return msgs

def gradio_messages_to_pairs(history_messages):
    pairs = []
    pending_user = None
    for m in history_messages or []:
        role = m.get("role")
        content = m.get("content", "")
        if role == "user":
            if pending_user is not None:
                pairs.append([pending_user, ""])
            pending_user = content
        elif role == "assistant":
            if pending_user is None:
                pairs.append(["", content])
            else:
                pairs.append([pending_user, content])
                pending_user = None
    if pending_user is not None:
        pairs.append([pending_user, ""])
    return pairs

# ---------- Ensure default chat ----------
def ensure_default_chat():
    rows = list_chats()
    if len(rows) == 0:
        cid = create_chat("Welcome to BuildWise")
        save_message(cid, "assistant", WELCOME_MSG)
        return cid
    return rows[0][0]

default_chat_id = ensure_default_chat()
choices = get_chat_choices()

default_choice = None
for c in choices:
    if c.startswith(f"{default_chat_id} "):
        default_choice = c
        break
default_choice = default_choice or (choices[0] if choices else None)

default_history_messages = rows_to_gradio_messages(load_messages(default_chat_id))

# ---------- CSS (Responsive + sticky composer + safe font) ----------
CSS = """
:root { color-scheme: light; }
html, body { height: 100%; margin: 0; background: #f6f7fb !important; }
body, * { font-family: system-ui, -apple-system, "Segoe UI", Roboto, Arial, "Noto Sans", sans-serif !important; }

.gradio-container { max-width: 1250px !important; margin: 0 auto !important; }
#pagewrap { height: 100vh; display: flex; flex-direction: column; }
#mainrow { flex: 1; min-height: 0; }

#sidebar {
  background: #ffffff !important;
  border-radius: 16px;
  padding: 14px;
  border: 1px solid #e9e9ef;
  min-width: 320px;
  height: 100%;
  overflow: auto;
}

#chatcol { height: 100%; display:flex; flex-direction: column; min-height:0; }

#chatbot {
  flex: 1;
  min-height: 0;
  background: #ffffff !important;
  border-radius: 16px;
  border: 1px solid #e9e9ef;
  overflow: auto;
  padding: 6px;
}

#composer_row {
  position: sticky;
  bottom: 0;
  background: #f6f7fb;
  padding-top: 10px;
  padding-bottom: 10px;
}

#sidebar, #sidebar * { font-size: 14.5px !important; line-height: 1.45 !important; }
#chatbot .message, #chatbot .message *, #chatbot .bubble, #chatbot .bubble *, #chatbot .prose, #chatbot .prose * {
  font-size: 15.5px !important;
  line-height: 1.55 !important;
}
#chatbot .bubble { padding: 10px 12px !important; border-radius: 14px !important; }
#composer textarea, #composer input, textarea, input { font-size: 15.5px !important; line-height: 1.45 !important; }
button, .gr-button { font-size: 14.5px !important; border-radius: 12px !important; }
footer { display:none !important; }

@media (max-width: 768px) {
  .gradio-container { max-width: 100% !important; padding: 0 10px !important; }
  #sidebar { min-width: 0 !important; height: auto !important; }
  #mainrow { flex-direction: column !important; }
  #chatcol { height: auto !important; min-height: 60vh; }
  #chatbot { height: 55vh !important; }
}
"""

theme = gr.themes.Soft()

# ---------- UI callbacks ----------
def load_chat_into_ui(choice):
    if not choice:
        return [], None
    chat_id = parse_chat_id(choice)
    return rows_to_gradio_messages(load_messages(chat_id)), chat_id

def new_chat():
    chat_id = create_chat("New chat")
    save_message(chat_id, "assistant", WELCOME_MSG)
    return (
        gr.update(choices=get_chat_choices(), value=format_chat_choice(chat_id, "New chat")),
        rows_to_gradio_messages(load_messages(chat_id)),
        chat_id
    )

def delete_current_chat(choice, chat_id):
    if chat_id is None and choice:
        chat_id = parse_chat_id(choice)
    if chat_id is None:
        return gr.update(choices=get_chat_choices()), [], None

    delete_chat_db(chat_id)

    rows = list_chats()
    if len(rows) == 0:
        new_id = create_chat("Welcome to BuildWise")
        save_message(new_id, "assistant", WELCOME_MSG)
        new_choice = format_chat_choice(new_id, "Welcome to BuildWise")
        return gr.update(choices=get_chat_choices(), value=new_choice), rows_to_gradio_messages(load_messages(new_id)), new_id

    new_id, new_title = rows[0]
    new_choice = format_chat_choice(new_id, new_title)
    return gr.update(choices=get_chat_choices(), value=new_choice), rows_to_gradio_messages(load_messages(new_id)), new_id

def respond_gradio(user_text, history_messages, chat_id):
    user_text = (user_text or "").strip()
    history_messages = history_messages or []

    if chat_id is None:
        chat_id = create_chat("New chat")
        save_message(chat_id, "assistant", WELCOME_MSG)
        history_messages = rows_to_gradio_messages(load_messages(chat_id))

    if not user_text:
        return history_messages, "", chat_id

    history_pairs = gradio_messages_to_pairs(history_messages)

    intent = detect_intent(user_text)
    context = retrieve_context(user_text, top_k=4)
    system_prompt = build_system_prompt(intent)

    raw = llm_answer(system_prompt, history_pairs, user_text, context)
    bot_text = clean_text(raw)

    save_message(chat_id, "user", user_text)
    save_message(chat_id, "assistant", bot_text)

    history_messages = history_messages + [
        {"role": "user", "content": user_text},
        {"role": "assistant", "content": bot_text},
    ]
    return history_messages, "", chat_id

def respond_safe(user_text, history_messages, chat_id):
    try:
        return respond_gradio(user_text, history_messages, chat_id)
    except Exception as e:
        history_messages = history_messages or []
        history_messages.append({"role": "assistant", "content": f"⚠️ Backend error: {repr(e)}"})
        return history_messages, "", chat_id

# ---------- Build app ----------
with gr.Blocks() as demo:
    with gr.Column(elem_id="pagewrap"):
        gr.Markdown("# BuildWise\nPC build + laptop buyer assistant (PH) — local ML, no paid API keys.")

        current_chat_id = gr.State(value=default_chat_id)

        with gr.Row(elem_id="mainrow"):
            with gr.Column(scale=1, elem_id="sidebar"):
                with gr.Row():
                    new_btn = gr.Button("➕ New chat", variant="primary")
                    del_btn = gr.Button("🗑️ Delete", variant="stop")
                chat_list = gr.Radio(choices=choices, label="Inbox", value=default_choice)

            with gr.Column(scale=3, elem_id="chatcol"):
                chatbot = gr.Chatbot(value=default_history_messages, label="BuildWise Chat", elem_id="chatbot")
                with gr.Row(elem_id="composer_row"):
                    user_box = gr.Textbox(placeholder="Message BuildWise…", show_label=False, elem_id="composer", scale=8)
                    send_btn = gr.Button("Send", scale=2)

        chat_list.change(fn=load_chat_into_ui, inputs=[chat_list], outputs=[chatbot, current_chat_id])
        new_btn.click(fn=new_chat, inputs=[], outputs=[chat_list, chatbot, current_chat_id])
        del_btn.click(fn=delete_current_chat, inputs=[chat_list, current_chat_id], outputs=[chat_list, chatbot, current_chat_id])

        user_box.submit(fn=respond_safe, inputs=[user_box, chatbot, current_chat_id], outputs=[chatbot, user_box, current_chat_id])
        send_btn.click(fn=respond_safe, inputs=[user_box, chatbot, current_chat_id], outputs=[chatbot, user_box, current_chat_id])




demo.queue(default_concurrency_limit=1).launch(
    share=True,
    debug=True,
    css=CSS,
    theme=theme
)
