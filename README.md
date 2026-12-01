# Memory-Enabled Conversation Agent

**Author:** Sasi Sundar (final-year project)

A chatbot that **remembers you between conversations**. Tell it your name, hobbies or goals
today, close it, open it tomorrow, and it still knows. It runs fully on your own computer
using a free local AI model (Ollama). No internet, no API key, no cost.

It comes in two forms that share the same brain and the same memory:
- **Web page** (`web.py`): chat in your browser, with a live "Long-term memory" panel.
- **Terminal program** (`cli.py`): chat in the terminal.

---

## 1. One-time setup

1. Install **Ollama** from https://ollama.com (already installed on this Mac).
2. Download the model once (about 3 GB):
   ```
   ollama pull qwen3.5:2b
   ```
3. Python 3.9 or newer is required (macOS already has it). **Nothing else to install.**
   The project uses only Python's built-in libraries.

## 2. How to open it

1. **Start Ollama.** Open the Ollama app (llama icon in the menu bar), or run `ollama serve` in a terminal.
2. Open **Terminal** and go to the project folder:
   ```
   cd ~/Desktop/"Memory Enabled conversion agent"/memory-agent
   ```
3. Choose one:

   **Web page**
   ```
   python3 web.py
   ```
   Your browser opens at http://localhost:8000. Type your name in the top box, then chat.
   Press `Ctrl + C` in the terminal to stop.

   **Terminal program**
   ```
   python3 cli.py
   ```
   Type your name, then chat. Commands: `/memories` (show what it remembers),
   `/forget` (erase memory), `/quit` (exit).

> **First message slow?** The very first reply can take 1–2 minutes while the model loads
> into memory. After that, replies take about a second. Start the app a couple of minutes
> before a demo; it begins loading the model as soon as it opens.

### Optional settings
| What | Command |
|---|---|
| Use the bigger, smarter model (needs more RAM) | `ollama pull qwen3.5:4b` then `MODEL=qwen3.5:4b python3 web.py` |
| Use another port if 8000 is busy | `PORT=8001 python3 web.py` |
| Run the self-tests (no Ollama needed) | `python3 -m unittest -v` |

---

## 3. How it works (plain English)

Humans have two kinds of memory, and so does this agent:

| | Short-term memory | Long-term memory |
|---|---|---|
| What | The current conversation | Facts about you |
| Example | "You asked about Python 2 messages ago" | "The user's name is Sasi." |
| Lasts | Until you close the chat / click *New chat* | Forever (until you click *Forget*) |
| Stored in | A list in memory (last 20 messages) | `data/<your-name>.json` on disk |

**Every time you send a message, two things happen:**

1. **Answering.** The agent builds a prompt for the AI made of:
   *your long-term facts* + *the recent conversation* + *your new message*,
   and sends it to the local Ollama model. Because your facts are included in every prompt,
   the AI "remembers" you even in a brand-new session.
2. **Remembering.** The agent asks the AI a second, hidden question:
   *"Does this message contain any new long-term facts about the user? Reply as a JSON list."*
   Each fact is checked by `is_worth_remembering()` (too short? too temporary?) and by a
   duplicate check, then saved to your JSON file. The web page shows it as "Remembered: …".

```
 you ──message──▶ Agent ──(facts + history + message)──▶ Ollama model ──▶ answer ──▶ you
                    │
                    └──"any new facts?"──▶ Ollama ──▶ filter ──▶ data/<name>.json
                                                               (read back next time)
```

Each name has its own memory file, so different users never see each other's facts.

### Files
| File | Purpose |
|---|---|
| `agent.py` | The brain: talks to Ollama, builds prompts, extracts and stores memories |
| `cli.py` | Terminal interface |
| `web.py` | Small web server for the browser interface |
| `static/index.html` | The chat web page |
| `test_agent.py` | Automatic self-tests (use a fake model, so they run without Ollama) |
| `data/` | Saved long-term memories, one JSON file per user |

### Safety and reliability
- If Ollama isn't running, the model isn't installed, or the model is slow, you get a clear
  message instead of a crash, and the app keeps running.
- If memory extraction fails, you still get your answer (memory is a bonus step).
- Memory files are written safely (temp file, then rename). A corrupted file is set aside
  automatically instead of crashing the app.
- Names are cleaned before being used as file names, so `../../` path tricks are blocked.
- The web server only listens on your own computer (`127.0.0.1`), and chat text is shown
  as plain text, so a reply can never inject code into the page.

---

## 4. Troubleshooting
| Message | Fix |
|---|---|
| "Cannot reach Ollama" | Open the Ollama app or run `ollama serve` |
| "Model 'qwen3.5:2b' is not installed" | `ollama pull qwen3.5:2b` |
| "The model is taking too long" | It's still loading. Wait a minute and resend |
| "Port 8000 is busy" | `PORT=8001 python3 web.py` |

## 5. References
The two-layer (short-term / long-term) memory idea was studied from the open-source tutorial
*"Implementing Long Term Memory in Agentic AI"* by Fareed Khan (MIT License),
https://github.com/FareedKhan-dev/langgraph-long-memory, a copy of which is in the
neighbouring `langgraph-long-memory/` folder. That tutorial uses LangGraph and a cloud
model. This project is a separate implementation using only the Python standard library and
a local Ollama model, with a terminal and a web interface.
