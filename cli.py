"""Terminal version of the memory agent.

Usage:  python3 cli.py            (asks for your name)
        python3 cli.py --user sasi
"""
import argparse

from agent import MODEL, Agent, AgentError, safe_user_id, warm_up

HELP = "Commands: /memories  /forget  /help  /quit"


def main():
    parser = argparse.ArgumentParser(description="Chat with a memory-enabled agent.")
    parser.add_argument("--user", help="your name (memories are saved per name)")
    args = parser.parse_args()

    agent = Agent()
    warm_up()
    try:
        user = args.user or input("Your name: ")
    except (EOFError, KeyboardInterrupt):
        return
    user = safe_user_id(user)
    count = len(agent.store.load(user))
    print(f"\nHi {user}! Model: {MODEL}. I remember {count} thing(s) about you.")
    print(HELP + "\n")

    history = []
    while True:
        try:
            message = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            return
        if not message:
            continue
        cmd = message.lower()
        if cmd in ("/quit", "/exit"):
            print("Bye!")
            return
        if cmd == "/help":
            print(HELP)
            continue
        if cmd == "/memories":
            memories = agent.store.load(user)
            print("\n".join("  - " + m["text"] for m in memories) or "  (no memories yet)")
            continue
        if cmd == "/forget":
            agent.store.clear(user)
            print("  All long-term memories deleted.")
            continue

        print("Agent: thinking...", end="\r", flush=True)
        try:
            answer, learned = agent.reply(user, history, message)
        except AgentError as e:
            print(f"Agent: [problem] {e}")
            continue
        except KeyboardInterrupt:
            print("\n  (cancelled)")
            continue
        print("Agent: " + answer)
        for fact in learned:
            print(f"  [remembered] {fact}")
        history += [{"role": "user", "content": message}, {"role": "assistant", "content": answer}]


if __name__ == "__main__":
    main()
