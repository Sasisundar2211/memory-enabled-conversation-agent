"""Self-checks. Run:  python3 -m unittest -v   (no Ollama or Cloudflare needed - uses fake providers)"""
import io
import json
import os
import tempfile
import time
import unittest
import urllib.request
from unittest import mock

import web
from agent import (
    Agent,
    AgentError,
    MemoryStore,
    _extract_gradio_video_url,
    _gradio_resolve_call,
    classify_memory,
    cloudflare_transcribe,
    huggingface_generate_video,
    load_env,
    parse_fact_list,
    safe_user_id,
)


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

    def test_parse_llama_style_variations(self):
        # Markdown bullets with preamble
        bullets = "Here are the extracted facts:\n- The user likes jazz.\n* The user lives in Austin.\n"
        self.assertEqual(
            parse_fact_list(bullets),
            ["The user likes jazz.", "The user lives in Austin."],
        )
        # Numbered lines with preamble
        numbered = "Sure!\n1. The user's name is Taylor.\n2) The user enjoys hiking."
        self.assertEqual(
            parse_fact_list(numbered),
            ["The user's name is Taylor.", "The user enjoys hiking."],
        )
        # JSON array inside markdown code fence with preamble
        fenced = 'Sure, here is the JSON:\n```json\n["The user plays piano."]\n```'
        self.assertEqual(parse_fact_list(fenced), ["The user plays piano."])

    def test_memory_store_delete(self):
        self.store.add("sasi", ["The user likes tea.", "The user likes chess."])
        memories = self.store.load("sasi")
        self.assertEqual(len(memories), 2)
        target_id = memories[0]["id"]
        self.assertTrue(self.store.delete("sasi", target_id))
        self.assertFalse(self.store.delete("sasi", target_id))
        self.assertFalse(self.store.delete("other", memories[1]["id"]))
        remaining = self.store.load("sasi")
        self.assertEqual(len(remaining), 1)
        self.assertEqual(remaining[0]["text"], "The user likes chess.")

    def test_load_env(self):
        env_path = os.path.join(self.tmp.name, ".env")
        with open(env_path, "w", encoding="utf-8") as f:
            f.write('# comment\nTEST_LOAD_ENV_A="hello"\nTEST_LOAD_ENV_B=world\n')
        os.environ.pop("TEST_LOAD_ENV_A", None)
        os.environ["TEST_LOAD_ENV_B"] = "keep_existing"
        try:
            load_env(env_path)
            self.assertEqual(os.environ.get("TEST_LOAD_ENV_A"), "hello")
            self.assertEqual(os.environ.get("TEST_LOAD_ENV_B"), "keep_existing")
        finally:
            os.environ.pop("TEST_LOAD_ENV_A", None)
            os.environ.pop("TEST_LOAD_ENV_B", None)


class _FakeHandler(web.Handler):
    def __init__(self, method, path, body=None, headers=None):
        self.command = method
        self.path = path
        self.request_version = "HTTP/1.1"
        if isinstance(body, (bytes, bytearray)):
            raw_body = bytes(body)
        elif body is not None:
            raw_body = json.dumps(body).encode()
        else:
            raw_body = b""
        self.rfile = io.BytesIO(raw_body)
        self.wfile = io.BytesIO()
        self.headers = dict(headers or {})
        if body is not None:
            self.headers.setdefault("Content-Length", str(len(raw_body)))
        self.response_status = None
        self.response_headers = {}

    def send_response(self, code, message=None):
        self.response_status = code

    def send_header(self, keyword, value):
        self.response_headers[keyword] = value

    def end_headers(self):
        pass

    def log_error(self, fmt, *args):
        pass


class WebRouteTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.media_dir = os.path.join(self.tmp.name, "media")
        os.makedirs(self.media_dir, exist_ok=True)
        self.orig_agent = web.agent

        def fake_image_gen(prompt, media_dir=self.media_dir):
            filename = "test_img.png"
            with open(os.path.join(media_dir, filename), "wb") as f:
                f.write(b"\x89PNG\r\n\x1a\nfake")
            return filename

        def fake_video_gen(prompt, media_dir=self.media_dir):
            filename = "test_vid.mp4"
            with open(os.path.join(media_dir, filename), "wb") as f:
                f.write(b"\x00\x00\x00\x18ftypmp42fake")
            return filename

        web.agent = Agent(
            store=MemoryStore(self.tmp.name),
            llm=fake_llm,
            image_gen=fake_image_gen,
            video_gen=fake_video_gen,
            media_dir=self.media_dir,
        )

    def tearDown(self):
        web.agent = self.orig_agent
        self.tmp.cleanup()

    def _request(self, method, path, body=None, headers=None):
        h = _FakeHandler(method, path, body, headers=headers)
        getattr(h, f"do_{method}")()
        return h.response_status, h.wfile.getvalue(), h.response_headers

    def test_chat_delete_memory_and_forget_routes(self):
        status, raw, _ = self._request("POST", "/api/chat", {"user": "sasi", "history": [], "message": "hi"})
        self.assertEqual(status, 200)
        chat_data = json.loads(raw.decode())
        self.assertEqual(chat_data["answer"], "Hello Sasi!")
        self.assertEqual(len(chat_data["learned"]), 2)

        status, raw, _ = self._request("GET", "/api/memories?user=sasi")
        self.assertEqual(status, 200)
        memories = json.loads(raw.decode())["memories"]
        self.assertEqual(len(memories), 2)

        mem_id = memories[0]["id"]
        status, raw, _ = self._request("DELETE", f"/api/memories/{mem_id}?user=sasi")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(raw.decode())["deleted"], mem_id)

        status, _, _ = self._request("DELETE", f"/api/memories/{mem_id}?user=sasi")
        self.assertEqual(status, 404)

        status, raw, _ = self._request("POST", "/api/forget", {"user": "sasi"})
        self.assertEqual(status, 200)
        status, raw, _ = self._request("GET", "/api/memories?user=sasi")
        self.assertEqual(json.loads(raw.decode())["memories"], [])

    def test_image_media_and_video_routes(self):
        status, raw, _ = self._request("POST", "/api/image", {"user": "sasi", "prompt": "a sunset"})
        self.assertEqual(status, 200)
        img_data = json.loads(raw.decode())
        self.assertEqual(img_data["url"], "/media/test_img.png")

        status, raw, headers = self._request("GET", img_data["url"])
        self.assertEqual(status, 200)
        self.assertEqual(headers.get("Content-Type"), "image/png")
        self.assertTrue(raw.startswith(b"\x89PNG"))

        status, _, _ = self._request("GET", "/media/missing.png")
        self.assertEqual(status, 404)

        status, raw, _ = self._request("POST", "/api/video", {"user": "sasi", "prompt": "a wave"})
        self.assertEqual(status, 200)
        vid_data = json.loads(raw.decode())
        self.assertEqual(vid_data["status"], "pending")
        self.assertTrue(vid_data["job_id"].startswith("vid_"))
        self.assertEqual(vid_data["raw_prompt"], "a wave")
        self.assertIn("enriched_prompt", vid_data)
        self.assertIn("used_memories", vid_data)
        final = self._poll_video_job(vid_data["job_id"])
        self.assertEqual(final["status"], "completed")

    def test_chat_visual_preference_enriches_image_prompt(self):
        seen_prompts = []

        def smart_llm(messages):
            last = messages[-1]["content"]
            if "JSON array" in last:
                if "cyberpunk neon" in last:
                    return '["The user loves cyberpunk neon watercolor style."]'
                return "[]"
            if "Known user memories:" in last:
                return "a cozy cat in cyberpunk neon watercolor style"
            return "Got it, I will remember your style!"

        def capture_image_gen(prompt, media_dir=self.media_dir):
            seen_prompts.append(prompt)
            filename = "enriched.png"
            with open(os.path.join(media_dir, filename), "wb") as f:
                f.write(b"\x89PNG\r\n\x1a\nfake")
            return filename

        web.agent = Agent(
            store=MemoryStore(self.tmp.name),
            llm=smart_llm,
            image_gen=capture_image_gen,
            media_dir=self.media_dir,
        )

        status, raw, _ = self._request(
            "POST",
            "/api/chat",
            {"user": "maya", "history": [], "message": "I love cyberpunk neon watercolor style."},
        )
        self.assertEqual(status, 200)
        self.assertEqual(
            json.loads(raw.decode())["learned"],
            ["The user loves cyberpunk neon watercolor style."],
        )

        status, raw, _ = self._request(
            "POST",
            "/api/image",
            {"user": "maya", "prompt": "a cozy cat"},
        )
        self.assertEqual(status, 200)
        img_data = json.loads(raw.decode())
        self.assertEqual(img_data["raw_prompt"], "a cozy cat")
        self.assertEqual(img_data["enriched_prompt"], "a cozy cat in cyberpunk neon watercolor style")
        self.assertEqual(
            img_data["used_memories"],
            ["The user loves cyberpunk neon watercolor style."],
        )
        self.assertEqual(seen_prompts, ["a cozy cat in cyberpunk neon watercolor style"])

        memories = web.agent.store.load("maya")
        self.assertTrue(any("enriched.png" in m["text"] for m in memories))

    def test_route_intent(self):
        self.assertEqual(web.agent.route_intent("What is my favorite color?"), "chat")
        self.assertEqual(web.agent.route_intent("Explain how memory works."), "chat")
        self.assertEqual(web.agent.route_intent("Generate an image of a red fox"), "image")
        self.assertEqual(web.agent.route_intent("Draw a cozy cabin in the woods"), "image")
        self.assertEqual(web.agent.route_intent("Create a video of ocean waves at sunset"), "video")
        self.assertEqual(web.agent.route_intent("Animate a rocket launching into space"), "video")

    def test_media_head_and_range_requests(self):
        payload = b"\x89PNG\r\n\x1a\n0123456789"
        with open(os.path.join(self.media_dir, "clip.png"), "wb") as f:
            f.write(payload)

        status, body, headers = self._request("HEAD", "/media/clip.png")
        self.assertEqual(status, 200)
        self.assertEqual(body, b"")
        self.assertEqual(headers.get("Accept-Ranges"), "bytes")
        self.assertEqual(headers.get("Content-Length"), str(len(payload)))
        self.assertEqual(headers.get("Content-Type"), "image/png")

        status, body, headers = self._request("GET", "/media/clip.png", headers={"Range": "bytes=0-3"})
        self.assertEqual(status, 206)
        self.assertEqual(body, payload[:4])
        self.assertEqual(headers.get("Accept-Ranges"), "bytes")
        self.assertEqual(headers.get("Content-Range"), f"bytes 0-3/{len(payload)}")
        self.assertEqual(headers.get("Content-Length"), "4")

        status, body, headers = self._request("GET", "/media/clip.png", headers={"Range": "bytes=8-"})
        self.assertEqual(status, 206)
        self.assertEqual(body, payload[8:])
        self.assertEqual(headers.get("Content-Range"), f"bytes 8-{len(payload) - 1}/{len(payload)}")

        status, body, headers = self._request("GET", "/media/clip.png", headers={"Range": "bytes=-4"})
        self.assertEqual(status, 206)
        self.assertEqual(body, payload[-4:])

        status, _, headers = self._request("GET", "/media/clip.png", headers={"Range": "bytes=999-1005"})
        self.assertEqual(status, 416)
        self.assertEqual(headers.get("Content-Range"), f"bytes */{len(payload)}")

    def _poll_video_job(self, job_id, timeout=2.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            status, raw, _ = self._request("GET", f"/api/video/{job_id}")
            self.assertEqual(status, 200)
            data = json.loads(raw.decode())
            if data["status"] in ("completed", "failed"):
                return data
            time.sleep(0.01)
        self.fail(f"Video job {job_id} did not finish within {timeout}s")

    def test_async_video_job_and_gradio_sse_polling(self):
        fake_mp4 = b"\x00\x00\x00\x18ftypmp42gradio"
        seen_requests = []

        class _FakeHTTPResponse:
            def __init__(self, body_bytes):
                self._bio = io.BytesIO(body_bytes)

            def read(self):
                return self._bio.read()

            def __iter__(self):
                return iter(self._bio.getvalue().splitlines(keepends=True))

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

        def fake_urlopen(req, timeout=None):
            url = req.full_url
            seen_requests.append((url, dict(req.header_items())))
            if url.endswith("/gradio_api/info"):
                info = {
                    "named_endpoints": {
                        "/generate_video": {
                            "parameters": [
                                {"parameter_name": "prompt", "parameter_has_default": False},
                                {"parameter_name": "duration", "parameter_has_default": True, "parameter_default": 3},
                            ]
                        }
                    }
                }
                return _FakeHTTPResponse(json.dumps(info).encode())
            if url.endswith("/gradio_api/call/generate_video"):
                payload = json.loads(req.data.decode())
                self.assertEqual(payload["data"], ["ocean waves at sunset", 3])
                return _FakeHTTPResponse(json.dumps({"event_id": "evt_123"}).encode())
            if url.endswith("/gradio_api/call/generate_video/evt_123"):
                sse = (
                    b"event: generating\n"
                    b"data: null\n\n"
                    b"event: complete\n"
                    b'data: [{"video": {"url": "https://example.hf.space/gradio_api/file=out.mp4"}}]\n\n'
                )
                return _FakeHTTPResponse(sse)
            if url == "https://example.hf.space/gradio_api/file=out.mp4":
                return _FakeHTTPResponse(fake_mp4)
            raise AssertionError(f"Unexpected URL: {url}")

        web.agent = Agent(
            store=MemoryStore(self.tmp.name),
            llm=fake_llm,
            video_gen=huggingface_generate_video,
            media_dir=self.media_dir,
        )

        with mock.patch.dict(
            os.environ,
            {
                "HF_VIDEO_SPACE_URL": "https://example.hf.space",
                "HF_VIDEO_API_NAME": "",
                "HF_TOKEN": "hf_test_token",
                "DEMO_FALLBACK": "false",
            },
        ), mock.patch.object(urllib.request, "urlopen", side_effect=fake_urlopen):
            status, raw, _ = self._request(
                "POST", "/api/video", {"user": "sasi", "prompt": "ocean waves at sunset"}
            )
            self.assertEqual(status, 200)
            submitted = json.loads(raw.decode())
            self.assertEqual(submitted["status"], "pending")
            self.assertTrue(submitted["job_id"].startswith("vid_"))

            final = self._poll_video_job(submitted["job_id"])

        self.assertEqual(final["status"], "completed")
        self.assertTrue(final["filename"].endswith(".mp4"))
        self.assertEqual(final["url"], f"/media/{final['filename']}")
        self.assertIsNone(final["error"])
        self.assertTrue(any(h.get("Authorization") == "Bearer hf_test_token" for _, h in seen_requests))

        status, body, headers = self._request("GET", final["url"])
        self.assertEqual(status, 200)
        self.assertEqual(body, fake_mp4)
        self.assertEqual(headers.get("Content-Type"), "video/mp4")

        status, _, _ = self._request("GET", "/api/video/vid_does_not_exist")
        self.assertEqual(status, 404)

    def test_video_demo_fallback_on_failure(self):
        cached_name = "cached_demo.mp4"
        with open(os.path.join(self.media_dir, cached_name), "wb") as f:
            f.write(b"\x00\x00\x00\x18ftypmp42cached")

        def failing_video_gen(prompt, media_dir=self.media_dir):
            raise AgentError("ZeroGPU quota exceeded")

        web.agent = Agent(
            store=MemoryStore(self.tmp.name),
            llm=fake_llm,
            video_gen=failing_video_gen,
            media_dir=self.media_dir,
        )

        with mock.patch.dict(os.environ, {"DEMO_FALLBACK": "true"}):
            status, raw, _ = self._request("POST", "/api/video", {"user": "sasi", "prompt": "neon city"})
            self.assertEqual(status, 200)
            job_id = json.loads(raw.decode())["job_id"]
            final = self._poll_video_job(job_id)

        self.assertEqual(final["status"], "completed")
        self.assertEqual(final["filename"], cached_name)
        self.assertEqual(final["url"], f"/media/{cached_name}")

        with mock.patch.dict(os.environ, {"DEMO_FALLBACK": "false"}):
            status, raw, _ = self._request("POST", "/api/video", {"user": "sasi", "prompt": "neon city"})
            self.assertEqual(status, 200)
            job_id = json.loads(raw.decode())["job_id"]
            failed = self._poll_video_job(job_id)

        self.assertEqual(failed["status"], "failed")
        self.assertIn("ZeroGPU quota exceeded", failed["error"])
        self.assertIsNone(failed["url"])

    def test_gradio_resolve_call_ltx_video_schema(self):
        schema = {
            "named_endpoints": {
                "/handle_image_upload_for_dims": {
                    "parameters": [
                        {"parameter_name": "image", "parameter_has_default": False},
                    ]
                },
                "/text_to_video": {
                    "parameters": [
                        {"parameter_name": "prompt", "parameter_has_default": False},
                        {"parameter_name": "negative_prompt", "parameter_has_default": True, "parameter_default": "blurry"},
                        {"parameter_name": "mode", "label": "Task", "parameter_has_default": True, "parameter_default": "image-to-video"},
                        {"parameter_name": "duration", "parameter_has_default": True, "parameter_default": 5},
                    ]
                },
            }
        }

        class _FakeInfoResp:
            def read(self):
                return json.dumps(schema).encode()

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

        with mock.patch.object(urllib.request, "urlopen", return_value=_FakeInfoResp()):
            endpoint, args = _gradio_resolve_call("https://lightricks-ltx-video-distilled.hf.space", "golden ocean sunset")

        self.assertEqual(endpoint, "text_to_video")
        self.assertEqual(args, ["golden ocean sunset", "blurry", "text-to-video", 5])

        # When /gradio_api/info is unavailable, fall back to the 13-element LTX-Video payload.
        with mock.patch.object(urllib.request, "urlopen", side_effect=OSError("info unavailable")):
            fb_endpoint, fb_args = _gradio_resolve_call("https://lightricks-ltx-video-distilled.hf.space", "golden ocean sunset")
        self.assertEqual(fb_endpoint, "text_to_video")
        self.assertEqual(len(fb_args), 13)
        self.assertEqual(
            fb_args,
            ["golden ocean sunset", "worst quality blurry", None, None, 512, 704, "text-to-video", 2, 9, 42, True, 1, True],
        )

    def test_load_env_strips_quotes_and_whitespace(self):
        env_file = os.path.join(self.tmp.name, ".env.quotes")
        with open(env_file, "w", encoding="utf-8") as f:
            f.write('HF_TOKEN="  hf_quoted_token  "\nSINGLE_QUOTED=\' value_here \'\n')
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("HF_TOKEN", None)
            os.environ.pop("SINGLE_QUOTED", None)
            load_env(env_file)
            self.assertEqual(os.environ.get("HF_TOKEN"), "hf_quoted_token")
            self.assertEqual(os.environ.get("SINGLE_QUOTED"), "value_here")

    def test_extract_gradio_video_url_nested_object(self):
        payload = [
            {
                "video": {
                    "path": "/tmp/gradio/abc/video.mp4",
                    "url": "https://lightricks-ltx-video-distilled.hf.space/gradio_api/file=/tmp/gradio/abc/video.mp4",
                    "orig_name": "video.mp4",
                },
                "subtitles": None,
            }
        ]
        url = _extract_gradio_video_url(payload, "https://lightricks-ltx-video-distilled.hf.space")
        self.assertEqual(
            url,
            "https://lightricks-ltx-video-distilled.hf.space/gradio_api/file=/tmp/gradio/abc/video.mp4",
        )

    def test_name_memories_excluded_from_visual_enrichment(self):
        seen_enrich_prompts = []

        def capture_llm(messages):
            content = messages[-1]["content"]
            seen_enrich_prompts.append(content)
            return "a serene bamboo forest in warm golden-hour lighting"

        web.agent = Agent(
            store=MemoryStore(self.tmp.name),
            llm=capture_llm,
            media_dir=self.media_dir,
        )
        web.agent.store.add(
            "taylor",
            [
                "The user's name is Taylor.",
                "The user is named Taylor.",
                "The user loves warm golden-hour lighting.",
                "Generated image (abc123.png) for: earlier test",
            ],
        )

        enriched, used = web.agent.enrich_prompt("taylor", "a bamboo forest", modality="video")
        self.assertEqual(enriched, "a serene bamboo forest in warm golden-hour lighting")
        self.assertEqual(used, ["The user loves warm golden-hour lighting."])
        self.assertEqual(len(seen_enrich_prompts), 1)
        self.assertNotIn("Taylor", seen_enrich_prompts[0])
        self.assertNotIn("abc123.png", seen_enrich_prompts[0])

    def test_auto_route_dispatches_all_modalities(self):
        # Chat dispatch
        status, raw, _ = self._request(
            "POST",
            "/api/auto",
            {"user": "sasi", "history": [], "message": "What is my favorite sport?"},
        )
        self.assertEqual(status, 200)
        chat_res = json.loads(raw.decode())
        self.assertEqual(chat_res["modality"], "chat")
        self.assertEqual(chat_res["answer"], "Hello Sasi!")
        self.assertIn("learned", chat_res)

        # Image dispatch
        status, raw, _ = self._request(
            "POST",
            "/api/auto",
            {"user": "sasi", "history": [], "message": "Generate an image of a snowy mountain"},
        )
        self.assertEqual(status, 200)
        img_res = json.loads(raw.decode())
        self.assertEqual(img_res["modality"], "image")
        self.assertEqual(img_res["url"], "/media/test_img.png")
        self.assertIn("enriched_prompt", img_res)
        self.assertIn("used_memories", img_res)

        # Video dispatch
        status, raw, _ = self._request(
            "POST",
            "/api/auto",
            {"user": "sasi", "history": [], "message": "Create a video of a calm ocean wave"},
        )
        self.assertEqual(status, 200)
        vid_res = json.loads(raw.decode())
        self.assertEqual(vid_res["modality"], "video")
        self.assertEqual(vid_res["status"], "pending")
        self.assertTrue(vid_res["job_id"].startswith("vid_"))
        final = self._poll_video_job(vid_res["job_id"])
        self.assertEqual(final["status"], "completed")

    def test_typed_memory_categories_and_enrichment_scope(self):
        self.assertEqual(classify_memory("The user's name is Taylor."), "identity")
        self.assertEqual(classify_memory("The user loves cyberpunk neon watercolor style."), "visual_style")
        self.assertEqual(classify_memory("The user wants no text in generated images."), "constraint")
        self.assertEqual(classify_memory("The user plays cricket on weekends."), "domain_fact")

        store = MemoryStore(self.tmp.name)
        store.add(
            "scoped",
            [
                "The user's name is Taylor.",
                "The user plays cricket on weekends.",
                "The user loves cyberpunk neon watercolor style.",
                "The user wants no text in generated images.",
            ],
        )
        saved = store.load("scoped")
        self.assertEqual(
            [m["category"] for m in saved],
            ["identity", "domain_fact", "visual_style", "constraint"],
        )

        seen_prompts = []

        def enrich_llm(messages):
            seen_prompts.append(messages[-1]["content"])
            return "a fox in cyberpunk neon watercolor style, no text"

        scoped_agent = Agent(store=store, llm=enrich_llm, media_dir=self.media_dir)
        enriched, used = scoped_agent.enrich_prompt("scoped", "a red fox", modality="image")
        self.assertEqual(enriched, "a fox in cyberpunk neon watercolor style, no text")
        self.assertEqual(
            used,
            [
                "The user loves cyberpunk neon watercolor style.",
                "The user wants no text in generated images.",
            ],
        )
        self.assertNotIn("Taylor", seen_prompts[0])
        self.assertNotIn("cricket", seen_prompts[0])

    def test_telemetry_fields_on_generation_routes(self):
        for method, path, body in [
            ("POST", "/api/chat", {"user": "sasi", "history": [], "message": "hello"}),
            ("POST", "/api/image", {"user": "sasi", "prompt": "a sunset"}),
            ("POST", "/api/auto", {"user": "sasi", "history": [], "message": "hello auto"}),
            ("POST", "/api/video", {"user": "sasi", "prompt": "a wave"}),
        ]:
            status, raw, _ = self._request(method, path, body)
            self.assertEqual(status, 200)
            data = json.loads(raw.decode())
            self.assertIn("provider", data)
            self.assertIsInstance(data["provider"], str)
            self.assertIn("latency_ms", data)
            self.assertGreaterEqual(data["latency_ms"], 0)
            if "job_id" in data:
                self._poll_video_job(data["job_id"])

    def test_transcribe_route_and_cloudflare_whisper(self):
        class _FakeWhisperResp:
            def read(self):
                return json.dumps({"success": True, "result": {"text": "Draw a cozy cabin"}}).encode()

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

        web.agent = Agent(
            store=MemoryStore(self.tmp.name),
            llm=fake_llm,
            transcribe_fn=cloudflare_transcribe,
            media_dir=self.media_dir,
        )

        with mock.patch.dict(
            os.environ,
            {"CLOUDFLARE_ACCOUNT_ID": "acct_1", "CLOUDFLARE_API_TOKEN": "tok_1"},
        ), mock.patch.object(urllib.request, "urlopen", return_value=_FakeWhisperResp()) as mocked_open:
            status, raw, _ = self._request(
                "POST",
                "/api/transcribe",
                b"RIFF\x00\x00\x00\x00WAVEfmt ",
                headers={"Content-Type": "audio/webm"},
            )

        self.assertEqual(status, 200)
        data = json.loads(raw.decode())
        self.assertEqual(data["text"], "Draw a cozy cabin")
        self.assertEqual(data["provider"], "cloudflare-whisper")
        self.assertIn("latency_ms", data)
        req_sent = mocked_open.call_args[0][0]
        self.assertIn("@cf/openai/whisper", req_sent.full_url)
        self.assertEqual(req_sent.get_header("Authorization"), "Bearer tok_1")


if __name__ == "__main__":
    unittest.main()
