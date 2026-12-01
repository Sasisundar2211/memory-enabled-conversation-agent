"""Core of the memory-enabled conversation agent.

Two memory layers:
  * short-term  - the recent messages of the current chat (passed in by the caller)
  * long-term   - facts about the user, saved as JSON in data/<user>.json and
                  injected into the system prompt in every future session.

Only the Python standard library is used; the LLM is a local Ollama model.
"""
import json
import os
import re
import socket
import tempfile
import threading
import urllib.error
import urllib.request
import uuid
from datetime import datetime

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
# 2b fits comfortably on an 8 GB Mac; use MODEL=qwen3.5:4b for better answers on bigger machines.
MODEL = os.environ.get("MODEL", "qwen3.5:2b")
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
MAX_HISTORY = 20          # short-term memory: how many recent messages the model sees
MAX_MESSAGE_CHARS = 4000  # reject absurdly long inputs
MAX_MEMORIES = 200        # cap per user so the prompt never explodes


class AgentError(Exception):
    """An error with a message that is safe and friendly to show the user."""


# ---------------------------------------------------------------- LLM access
def ollama_chat(messages, timeout=300):
    """Send a chat to Ollama and return the reply text."""
    body = json.dumps({
        "model": MODEL,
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
            raise AgentError(f"Model '{MODEL}' is not installed. Run:  ollama pull {MODEL}")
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


def warm_up():
    """Load the model in the background at startup; the first load can take 1-2 minutes."""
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
Reply with ONLY a JSON array of strings.

Already known:
{known}

User's latest message:
{message}"""


def parse_fact_list(text):
    """Pull a JSON list of strings out of model output, tolerating extra chatter."""
    match = re.search(r"\[.*\]", text, flags=re.S)
    if not match:
        return []
    try:
        items = json.loads(match.group(0))
    except ValueError:
        return []
    return [i.strip() for i in items if isinstance(i, str) and i.strip()]


# --------------------------------------------------------------------- agent
class Agent:
    def __init__(self, store=None, llm=ollama_chat):
        self.store = store or MemoryStore()
        self.llm = llm  # swappable so tests can run without Ollama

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
        except AgentError:
            return []  # memory is a bonus; never fail the reply because of it
        facts = [f for f in parse_fact_list(raw) if is_worth_remembering(f)]
        return self.store.add(user_id, facts)
