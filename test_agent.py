"""Self-checks. Run:  python3 -m unittest -v   (no Ollama needed - uses a fake model)"""
import os
import tempfile
import unittest

from agent import Agent, AgentError, MemoryStore, parse_fact_list, safe_user_id


def fake_llm(messages):
    # Extraction calls contain "JSON array"; normal chat calls do not.
    if "JSON array" in messages[-1]["content"]:
        return 'Sure! ["The user\'s name is Sasi.", "The user likes cricket."]'
    return "Hello Sasi!"


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = MemoryStore(self.tmp.name)
        self.agent = Agent(self.store, llm=fake_llm)

    def tearDown(self):
        self.tmp.cleanup()

    def test_remembers_across_sessions(self):
        answer, learned = self.agent.reply("sasi", [], "I'm Sasi and I love cricket")
        self.assertEqual(answer, "Hello Sasi!")
        self.assertEqual(len(learned), 2)
        # A brand-new Agent (new session) still sees the memory in its prompt.
        fresh = Agent(MemoryStore(self.tmp.name), llm=fake_llm)
        self.assertIn("likes cricket", fresh.system_prompt("sasi"))

    def test_no_duplicates(self):
        self.agent.reply("sasi", [], "hi")
        _, learned = self.agent.reply("sasi", [], "hi again")
        self.assertEqual(learned, [])
        self.assertEqual(len(self.store.load("sasi")), 2)

    def test_users_are_separate_and_forget_works(self):
        self.agent.reply("a", [], "hi")
        self.assertEqual(self.store.load("b"), [])
        self.store.clear("a")
        self.assertEqual(self.store.load("a"), [])

    def test_bad_input(self):
        with self.assertRaises(AgentError):
            self.agent.reply("x", [], "   ")
        with self.assertRaises(AgentError):
            self.agent.reply("x", [], "a" * 5000)
        # Garbage history entries are ignored rather than crashing.
        answer, _ = self.agent.reply("x", [None, {"role": "hacker"}, 5], "hi")
        self.assertTrue(answer)

    def test_memory_failure_does_not_break_reply(self):
        def flaky(messages):
            if "JSON array" in messages[-1]["content"]:
                raise AgentError("down")
            return "ok"
        answer, learned = Agent(self.store, llm=flaky).reply("x", [], "hi")
        self.assertEqual((answer, learned), ("ok", []))

    def test_corrupt_file_recovers(self):
        with open(os.path.join(self.tmp.name, "bob.json"), "w") as f:
            f.write("{not json")
        self.assertEqual(self.store.load("bob"), [])

    def test_parse_and_safe_names(self):
        self.assertEqual(parse_fact_list("no list here"), [])
        self.assertEqual(parse_fact_list('[1, "ok fact", ""]'), ["ok fact"])
        self.assertEqual(safe_user_id("../../etc/passwd"), "______etc_passwd")
        self.assertEqual(safe_user_id(""), "guest")


if __name__ == "__main__":
    unittest.main()
