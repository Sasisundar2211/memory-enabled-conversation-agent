"""Core of the memory-enabled conversation agent.

Two memory layers:
  * short-term  - the recent messages of the current chat (passed in by the caller)
  * long-term   - facts about the user, saved as JSON in data/<user>.json and
                  injected into the system prompt in every future session.

Only the Python standard library is used; the LLM uses Cloudflare Workers AI
when credentials are configured in .env / environment, falling back to a local Ollama model.
"""
import base64
import json
import logging
import os
import re
import socket
import tempfile
import threading
import urllib.error
import urllib.request
import uuid
from datetime import datetime


logger = logging.getLogger(__name__)


def load_env(path=None):
    """Load key=value pairs from .env into os.environ without overwriting existing vars."""
    env_path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    try:
        with open(env_path, encoding="utf-8") as f:
            lines = f.readlines()
    except OSError:
        return
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
            val = val[1:-1]
        if key:
            os.environ.setdefault(key, val)


load_env()

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
# 2b fits comfortably on an 8 GB Mac; use MODEL=qwen3.5:4b for better answers on bigger machines.
OLLAMA_MODEL = os.environ.get("MODEL", "qwen3.5:2b")
CF_MODEL = os.environ.get("CF_MODEL", "@cf/meta/llama-3.1-8b-instruct")
CF_IMAGE_MODEL = os.environ.get("CF_IMAGE_MODEL", "@cf/black-forest-labs/flux-1-schnell")


def is_cloudflare_active():
    """Return True when both Cloudflare Workers AI credentials are set."""
    return bool(
        os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
        and os.environ.get("CLOUDFLARE_API_TOKEN", "").strip()
    )


MODEL = CF_MODEL if is_cloudflare_active() else OLLAMA_MODEL
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
MEDIA_DIR = os.path.join(DATA_DIR, "media")
MAX_HISTORY = 20          # short-term memory: how many recent messages the model sees
MAX_MESSAGE_CHARS = 4000  # reject absurdly long inputs
MAX_MEMORIES = 200        # cap per user so the prompt never explodes


class AgentError(Exception):
    """An error with a message that is safe and friendly to show the user."""


# ---------------------------------------------------------------- LLM access
def ollama_chat(messages, timeout=300):
    """Send a chat to Ollama and return the reply text."""
    body = json.dumps({
        "model": OLLAMA_MODEL,
        "messages": messages,
        "stream": False,
        "think": False,  # qwen3.x "thinking" mode is slow; we only want the answer
        "keep_alive": "30m",  # keep the model loaded so replies stay fast during a demo
    }).encode()
    req = urllib.request.Request(
        OLLAMA_URL + "/api/chat", data=body, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="replace")
        if "not found" in detail:
            raise AgentError(f"Model '{OLLAMA_MODEL}' is not installed. Run:  ollama pull {OLLAMA_MODEL}")
        raise AgentError(f"Ollama returned an error: {detail[:200]}")
    except socket.timeout:
        raise AgentError("The model is taking too long (it may still be loading). Wait a minute and try again.")
    except urllib.error.URLError as e:
        if isinstance(e.reason, socket.timeout):
            raise AgentError("The model is taking too long (it may still be loading). Wait a minute and try again.")
        raise AgentError("Cannot reach Ollama. Open the Ollama app (or run 'ollama serve') and try again.")
    except (ConnectionError, OSError):
        raise AgentError("Cannot reach Ollama. Open the Ollama app (or run 'ollama serve') and try again.")
    except ValueError:
        raise AgentError("Ollama sent back something that is not JSON.")
    text = data.get("message", {}).get("content", "")
    # Some models still emit <think>...</think>; never show that to the user.
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def _cf_credentials():
    account_id = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
    api_token = os.environ.get("CLOUDFLARE_API_TOKEN", "").strip()
    if not account_id or not api_token:
        raise AgentError("Cloudflare Workers AI requires CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN.")
    return account_id, api_token


def cloudflare_chat(messages, timeout=120):
    """Send a chat to Cloudflare Workers AI and return the reply text."""
    account_id, api_token = _cf_credentials()
    url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{CF_MODEL}"
    body = json.dumps({"messages": messages}).encode()
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Authorization": f"Bearer {api_token}",
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="replace")
        raise AgentError(f"Cloudflare AI returned an error: {detail[:200]}")
    except socket.timeout:
        raise AgentError("Cloudflare AI timed out. Please try again.")
    except urllib.error.URLError as e:
        if isinstance(e.reason, socket.timeout):
            raise AgentError("Cloudflare AI timed out. Please try again.")
        raise AgentError("Cannot reach Cloudflare Workers AI. Check your network connection.")
    except (ConnectionError, OSError):
        raise AgentError("Cannot reach Cloudflare Workers AI. Check your network connection.")
    except ValueError:
        raise AgentError("Cloudflare AI sent back something that is not JSON.")

    if not data.get("success", True):
        errors = data.get("errors") or []
        raise AgentError(f"Cloudflare AI error: {str(errors)[:200]}")

    result = data.get("result") or {}
    text = result.get("response", "")
    if not text and isinstance(result.get("choices"), list) and result["choices"]:
        text = result["choices"][0].get("message", {}).get("content", "")
    return re.sub(r"<think>.*?</think>", "", str(text), flags=re.S).strip()


def default_chat(messages, timeout=300):
    """Use Cloudflare Workers AI when configured, otherwise fall back to local Ollama."""
    if is_cloudflare_active():
        return cloudflare_chat(messages, timeout=min(timeout, 120))
    return ollama_chat(messages, timeout=timeout)


def _detect_image_ext(raw_bytes):
    if raw_bytes.startswith(b"\x89PNG"):
        return "png"
    if raw_bytes.startswith(b"\xff\xd8\xff"):
        return "jpg"
    if raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP":
        return "webp"
    return "png"


def cloudflare_generate_image(prompt, media_dir=MEDIA_DIR, timeout=120):
    """Generate an image via Cloudflare Workers AI flux-1-schnell and save it under media_dir."""
    account_id, api_token = _cf_credentials()
    url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{CF_IMAGE_MODEL}"
    body = json.dumps({"prompt": prompt}).encode()
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Authorization": f"Bearer {api_token}",
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            content_type = (resp.headers.get("Content-Type") or "").lower()
            raw = resp.read()
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="replace")
        raise AgentError(f"Cloudflare image generation failed: {detail[:200]}")
    except socket.timeout:
        raise AgentError("Image generation timed out. Please try again.")
    except urllib.error.URLError as e:
        if isinstance(e.reason, socket.timeout):
            raise AgentError("Image generation timed out. Please try again.")
        raise AgentError("Cannot reach Cloudflare Workers AI. Check your network connection.")
    except (ConnectionError, OSError):
        raise AgentError("Cannot reach Cloudflare Workers AI. Check your network connection.")

    if "application/json" in content_type or raw.lstrip().startswith(b"{"):
        try:
            data = json.loads(raw.decode())
        except ValueError:
            raise AgentError("Cloudflare image API sent invalid JSON.")
        if not data.get("success", True):
            errors = data.get("errors") or []
            raise AgentError(f"Cloudflare image error: {str(errors)[:200]}")
        b64 = (data.get("result") or {}).get("image")
        if not b64:
            raise AgentError("Cloudflare image API did not return image data.")
        try:
            image_bytes = base64.b64decode(b64)
        except ValueError:
            raise AgentError("Cloudflare image API returned invalid base64 image data.")
    else:
        image_bytes = raw

    if not image_bytes:
        raise AgentError("Cloudflare image API returned empty image data.")

    ext = _detect_image_ext(image_bytes)
    os.makedirs(media_dir, exist_ok=True)
    filename = f"{uuid.uuid4().hex}.{ext}"
    fd, tmp = tempfile.mkstemp(dir=media_dir, suffix=".tmp")
    with os.fdopen(fd, "wb") as f:
        f.write(image_bytes)
    os.replace(tmp, os.path.join(media_dir, filename))
    return filename


def warm_up():
    """Load the local Ollama model in the background at startup (skipped in Cloudflare mode)."""
    if is_cloudflare_active():
        return

    def run():
        try:
            ollama_chat([{"role": "user", "content": "hi"}])
        except AgentError:
            pass  # the real request will report the problem to the user
    threading.Thread(target=run, daemon=True).start()


# ---------------------------------------------------------- long-term memory
def safe_user_id(user_id):
    """Turn any name into a safe file name (prevents ../../ path tricks)."""
    cleaned = re.sub(r"[^A-Za-z0-9_-]", "_", (user_id or "").strip())[:40]
    return cleaned or "guest"


class MemoryStore:
    """Long-term memories stored as one JSON file per user."""

    def __init__(self, data_dir=DATA_DIR):
        self.data_dir = data_dir
        self._lock = threading.Lock()  # the web server handles requests in threads
        os.makedirs(data_dir, exist_ok=True)

    def _path(self, user_id):
        return os.path.join(self.data_dir, safe_user_id(user_id) + ".json")

    def load(self, user_id):
        try:
            with open(self._path(user_id), encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, list) else []
        except FileNotFoundError:
            return []
        except (ValueError, OSError):
            # A corrupted file must not crash the app; keep a copy and start fresh.
            path = self._path(user_id)
            try:
                os.replace(path, path + ".corrupt")
            except OSError:
                pass
            return []

    def _save(self, user_id, memories):
        # Write to a temp file then rename: a crash mid-write never loses the old file.
        fd, tmp = tempfile.mkstemp(dir=self.data_dir, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(memories, f, indent=2, ensure_ascii=False)
        os.replace(tmp, self._path(user_id))

    def add(self, user_id, facts):
        """Add new facts, skipping exact duplicates. Returns the facts actually added."""
        with self._lock:
            memories = self.load(user_id)
            known = {m.get("text", "").lower() for m in memories}
            added = []
            for fact in facts:
                if fact.lower() not in known:
                    memories.append({
                        "id": str(uuid.uuid4()),
                        "text": fact,
                        "created": datetime.now().isoformat(timespec="seconds"),
                    })
                    known.add(fact.lower())
                    added.append(fact)
            if added:
                self._save(user_id, memories[-MAX_MEMORIES:])
            return added

    def delete(self, user_id, memory_id):
        """Delete a single memory by ID. Returns True if found and removed."""
        with self._lock:
            memories = self.load(user_id)
            remaining = [m for m in memories if m.get("id") != memory_id]
            if len(remaining) == len(memories):
                return False
            self._save(user_id, remaining)
            return True

    def clear(self, user_id):
        with self._lock:
            self._save(user_id, [])


# ------------------------------------------------------- deciding what to keep
def is_worth_remembering(fact):
    """Decide whether an extracted fact should be stored long-term.

    This is the agent's "judgement" about what matters. Default rule:
    keep facts that are a sensible length and are not obviously temporary.
    """
    fact = fact.strip()
    if not (5 <= len(fact) <= 200):
        return False
    temporary = ("right now", "today", "at the moment", "currently feeling")
    return not any(word in fact.lower() for word in temporary)


EXTRACT_PROMPT = """You extract long-term facts about the USER from their latest message.
List EVERY separate fact: name, likes/dislikes, hobbies, sports, goals, job/studies, important people.
Write one short sentence per fact, starting with "The user", e.g.
["The user's name is Priya.", "The user likes chess.", "The user studies medicine."]
Only facts the user STATES about themselves. A question is not a fact
("What food do I like?" gives []). Do NOT repeat facts already known.
If there is nothing new, return [].
Reply with ONLY a valid JSON array of strings (no markdown, no bullets, no prose).

Already known:
{known}

User's latest message:
{message}"""

ENRICH_PROMPT = """You rewrite a user's {modality} generation prompt to incorporate relevant long-term memories about the user (visual styles, favorite colors, characters, settings, preferences) while preserving their original request.
If none of the memories are relevant to this {modality} prompt, return the original prompt unchanged.
Reply with ONLY the final rewritten prompt string — no preamble or explanation.

Known user memories:
{known}

Original {modality} prompt:
{prompt}"""

_VIDEO_INTENT_RE = re.compile(
    r"\b(?:generate|create|make|render|animate|produce|shoot)\b.*\b(?:video|clip|animation|movie|reel|footage)\b"
    r"|\b(?:video of|animate (?:a|an|the)|make a video|create a video|generate a video)\b",
    re.I,
)
_IMAGE_INTENT_RE = re.compile(
    r"\b(?:generate|create|make|draw|paint|sketch|render|illustrate|design|show me)\b.*\b(?:image|picture|photo|illustration|drawing|painting|portrait|artwork|wallpaper|logo|poster|icon|diagram)\b"
    r"|\b(?:draw|paint|sketch|illustrate)\s+(?:a|an|the|me)\b"
    r"|^\s*(?:imagine|visualize)\b",
    re.I,
)


def parse_fact_list(text):
    """Extract a list of fact strings from JSON arrays, bullets, or numbered lists."""
    if not isinstance(text, str) or not text.strip():
        return []

    decoder = json.JSONDecoder()
    for match in re.finditer(r"\[", text):
        try:
            items, _ = decoder.raw_decode(text, match.start())
        except ValueError:
            continue
        if isinstance(items, list):
            return [i.strip() for i in items if isinstance(i, str) and i.strip()]

    # Fallback for models that emit markdown bullets or numbered lines instead of JSON.
    facts = []
    for line in text.splitlines():
        m = re.match(r"^\s*(?:[-*•]+|\d+[.)])\s+(.+)$", line)
        if not m:
            continue
        item = m.group(1).strip().rstrip(",").strip()
        if len(item) >= 2 and item[0] == item[-1] and item[0] in ('"', "'"):
            item = item[1:-1].strip()
        if item and item.lower() not in ("[]", "none", "nothing", "(nothing)"):
            facts.append(item)
    return facts


# --------------------------------------------------------------------- agent
class Agent:
    def __init__(self, store=None, llm=None, image_gen=None, media_dir=MEDIA_DIR):
        self.store = store or MemoryStore()
        self.llm = llm or default_chat  # swappable so tests can run without external APIs
        self.image_gen = image_gen or cloudflare_generate_image
        self.media_dir = media_dir

    def enrich_prompt(self, user_id, prompt, modality="image"):
        """Rewrite a generation prompt with relevant long-term memories for `modality`."""
        memories = self.store.load(user_id)
        used_memories = [m["text"] for m in memories if isinstance(m, dict) and m.get("text")]
        if not used_memories:
            return prompt, []
        known = "\n".join("- " + text for text in used_memories)
        llm_prompt = ENRICH_PROMPT.format(modality=modality, known=known, prompt=prompt)
        try:
            enriched = (self.llm([{"role": "user", "content": llm_prompt}]) or "").strip()
        except AgentError:
            return prompt, []
        return (enriched or prompt), used_memories

    def route_intent(self, message):
        """Classify a user message into 'chat', 'image', or 'video'."""
        text = (message or "").strip()
        if not text:
            return "chat"
        if _VIDEO_INTENT_RE.search(text):
            return "video"
        if _IMAGE_INTENT_RE.search(text):
            return "image"
        return "chat"

    def generate_image(self, user_id, prompt):
        """Enrich `prompt` from memory, generate an image, and record memory."""
        prompt = (prompt or "").strip()
        if not prompt:
            raise AgentError("Please provide an image prompt.")
        if len(prompt) > MAX_MESSAGE_CHARS:
            raise AgentError(f"Prompt too long (max {MAX_MESSAGE_CHARS} characters).")
        enriched_prompt, used_memories = self.enrich_prompt(user_id, prompt, "image")
        filename = self.image_gen(enriched_prompt, media_dir=self.media_dir)
        learned = self.remember(user_id, prompt)
        self.store.add(user_id, [f"Generated image ({filename}) for: {prompt[:120]}"])
        return {
            "filename": filename,
            "url": f"/media/{filename}",
            "raw_prompt": prompt,
            "enriched_prompt": enriched_prompt,
            "used_memories": used_memories,
            "learned": learned,
        }

    def generate_video(self, user_id, prompt):
        """Enrich `prompt` from memory, queue a stub video job, and record memory."""
        prompt = (prompt or "").strip()
        if not prompt:
            raise AgentError("Please provide a video prompt.")
        if len(prompt) > MAX_MESSAGE_CHARS:
            raise AgentError(f"Prompt too long (max {MAX_MESSAGE_CHARS} characters).")
        enriched_prompt, used_memories = self.enrich_prompt(user_id, prompt, "video")
        learned = self.remember(user_id, prompt)
        job_id = f"vid_{uuid.uuid4().hex[:12]}"
        self.store.add(user_id, [f"Requested video ({job_id}) for: {prompt[:120]}"])
        return {
            "job_id": job_id,
            "status": "pending",
            "raw_prompt": prompt,
            "enriched_prompt": enriched_prompt,
            "used_memories": used_memories,
            "learned": learned,
        }

    def system_prompt(self, user_id):
        memories = self.store.load(user_id)
        known = "\n".join("- " + m["text"] for m in memories) or "(nothing yet)"
        return (
            "You are a friendly, helpful AI assistant with long-term memory.\n"
            "Facts you remember about the USER (the person you are talking to, not you):\n"
            f"{known}\n"
            "Use these facts naturally when relevant, speaking to the user as 'you'. "
            "Keep answers concise."
        )

    def reply(self, user_id, history, message):
        """Answer `message` given short-term `history`; then update long-term memory.

        Returns (answer_text, list_of_newly_remembered_facts).
        """
        message = (message or "").strip()
        if not message:
            raise AgentError("Please type a message.")
        if len(message) > MAX_MESSAGE_CHARS:
            raise AgentError(f"Message too long (max {MAX_MESSAGE_CHARS} characters).")

        clean_history = [
            {"role": h["role"], "content": str(h["content"])[:MAX_MESSAGE_CHARS]}
            for h in (history or [])
            if isinstance(h, dict) and h.get("role") in ("user", "assistant") and h.get("content")
        ][-MAX_HISTORY:]

        messages = [{"role": "system", "content": self.system_prompt(user_id)}]
        messages += clean_history + [{"role": "user", "content": message}]
        answer = self.llm(messages) or "(the model returned an empty reply)"

        return answer, self.remember(user_id, message)

    def remember(self, user_id, message):
        """Ask the model which facts in the message are worth keeping, and store them."""
        known = "\n".join("- " + m["text"] for m in self.store.load(user_id)) or "(nothing)"
        prompt = EXTRACT_PROMPT.format(known=known, message=message)
        try:
            raw = self.llm([{"role": "user", "content": prompt}])
        except AgentError as e:
            logger.warning("Memory extraction failed for user %r: %s", user_id, e)
            return []  # memory is a bonus; never fail the reply because of it
        parsed = parse_fact_list(raw)
        if raw and raw.strip() and not parsed and "[]" not in raw:
            logger.warning("Memory extraction returned unparseable output for user %r: %r", user_id, raw[:200])
        facts = [f for f in parsed if is_worth_remembering(f)]
        return self.store.add(user_id, facts)
