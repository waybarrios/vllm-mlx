# SPDX-License-Identifier: Apache-2.0
"""Tests for the Gradio chat app request payload behavior."""

import sys

import pytest

from vllm_mlx import gradio_app


class DummyResponse:
    """Minimal mock response object for requests.post."""

    def __init__(self, content: str):
        self._content = content

    def raise_for_status(self):
        return None

    def json(self):
        return {"choices": [{"message": {"content": self._content}}]}


def test_create_chat_function_uses_default_served_model_name(monkeypatch):
    captured = {}

    def fake_post(url, json, timeout):
        captured["url"] = url
        captured["json"] = json
        captured["timeout"] = timeout
        return DummyResponse("ok")

    monkeypatch.setattr(gradio_app.requests, "post", fake_post)

    chat_fn = gradio_app.create_chat_function(
        server_url="http://localhost:8000",
        max_tokens=128,
        temperature=0.3,
    )
    output = chat_fn({"text": "hello", "files": []}, history=[])

    assert output == "ok"
    assert captured["url"] == "http://localhost:8000/v1/chat/completions"
    assert captured["json"]["model"] == "default"


def test_chat_function_does_not_print_prompt_or_file_details(monkeypatch, capsys):
    monkeypatch.setattr(
        gradio_app.requests, "post", lambda *args, **kwargs: DummyResponse("ok")
    )
    chat_fn = gradio_app.create_chat_function(
        server_url="http://localhost:8000",
        max_tokens=16,
        temperature=0.0,
    )

    assert chat_fn({"text": "private prompt", "files": []}, history=[]) == "ok"
    captured = capsys.readouterr()
    assert "private prompt" not in captured.out


def test_create_chat_function_uses_configured_served_model_name(monkeypatch):
    captured = {}

    def fake_post(url, json, timeout):
        captured["url"] = url
        captured["json"] = json
        captured["timeout"] = timeout
        return DummyResponse("ok")

    monkeypatch.setattr(gradio_app.requests, "post", fake_post)

    chat_fn = gradio_app.create_chat_function(
        server_url="http://localhost:8000",
        max_tokens=128,
        temperature=0.3,
        served_model_name="my-served-model",
    )
    output = chat_fn({"text": "hello", "files": []}, history=[])

    assert output == "ok"
    assert captured["json"]["model"] == "my-served-model"


def test_create_chat_function_does_not_replay_historical_media(monkeypatch):
    captured_requests = []

    chat_fn = _video_chat_fn(monkeypatch, captured_requests)
    encoded = []

    def encode_video(path):
        encoded.append(path)
        return f"data:video/quicktime;base64,{len(encoded)}", "video"

    monkeypatch.setattr(gradio_app, "encode_file_to_base64", encode_video)
    chat_fn(
        {"text": "Identify the instrument.", "files": ["clip.mov", "other.mov"]},
        history=[],
    )
    chat_fn(
        {"text": "What pattern is on the strap?", "files": []},
        history=[
            _user_turn("Identify the instrument.", "clip.mov", "other.mov"),
            {"role": "assistant", "content": "An electric guitar."},
        ],
    )

    first_messages = captured_requests[0]["messages"]
    assert encoded == ["clip.mov", "other.mov"]
    assert [part["type"] for part in first_messages[0]["content"]] == [
        "text",
        "video_url",
        "video_url",
    ]

    follow_up_messages = captured_requests[1]["messages"]
    assert all(isinstance(message["content"], str) for message in follow_up_messages)
    assert gradio_app.OMITTED_MEDIA_NOTE in follow_up_messages[0]["content"]
    assert "data:video/" not in str(follow_up_messages)


def _user_turn(text: str, *files: str) -> dict:
    """A user turn as Gradio 6 hands it to the chat function."""
    parts = [{"type": "file", "file": {"path": f}, "alt_text": None} for f in files]
    parts.append({"type": "text", "text": text})
    return {"role": "user", "content": parts}


def _video_chat_fn(monkeypatch, captured_requests: list):
    def fake_post(url, json, timeout):
        captured_requests.append(json)
        return DummyResponse("ok")

    monkeypatch.setattr(gradio_app.requests, "post", fake_post)
    monkeypatch.setattr(
        gradio_app,
        "encode_file_to_base64",
        lambda path: ("data:video/quicktime;base64,AAAA", "video"),
    )
    return gradio_app.create_chat_function(
        server_url="http://localhost:8000",
        max_tokens=128,
        temperature=0.3,
    )


def test_interleaved_sessions_do_not_share_media_markers(monkeypatch):
    """One chat function serves every browser session (review on #733).

    Session A attaches a video; session B is text-only; a third session starts
    a new chat in between. Each follow-up must see markers for its own history
    only - B never inherits A's marker, and B's new chat cannot erase A's.
    """
    captured = []
    chat_fn = _video_chat_fn(monkeypatch, captured)
    a_history = [
        _user_turn("Identify the instrument.", "clip.mov"),
        {"role": "assistant", "content": "A guitar."},
    ]
    b_history = [_user_turn("Hello"), {"role": "assistant", "content": "Hi."}]

    chat_fn({"text": "Identify the instrument.", "files": ["clip.mov"]}, history=[])
    chat_fn({"text": "A: strap pattern?", "files": []}, history=a_history)
    chat_fn({"text": "B: anything?", "files": []}, history=b_history)
    chat_fn({"text": "C: new chat", "files": []}, history=[])
    chat_fn({"text": "A: and the body?", "files": []}, history=a_history)
    chat_fn({"text": "B: still nothing?", "files": []}, history=b_history)

    _, a1, b1, c, a2, b2 = (r["messages"] for r in captured)
    for messages in (b1, c, b2):
        assert "data:video/" not in str(messages)
        assert "clip.mov" not in str(messages)
        assert gradio_app.OMITTED_MEDIA_NOTE not in str(messages)
    assert c == [{"role": "user", "content": "C: new chat"}]
    for messages in (a1, a2):
        assert "Identify the instrument." in messages[0]["content"]
        assert gradio_app.OMITTED_MEDIA_NOTE in messages[0]["content"]
        assert messages[1]["content"] == "A guitar."


def test_retry_encodes_only_the_current_gradio_uploads(monkeypatch, tmp_path):
    monkeypatch.setenv("GRADIO_TEMP_DIR", str(tmp_path))
    image = tmp_path / "photo.png"
    video = tmp_path / "clip.mp4"
    image.write_bytes(b"image")
    video.write_bytes(b"video")
    captured = []

    def fake_post(url, json, timeout):
        captured.append(json["messages"])
        return DummyResponse("ok")

    monkeypatch.setattr(gradio_app.requests, "post", fake_post)
    chat = gradio_app.create_chat_function("http://localhost:8000", 128, 0.3)
    # Gradio 6 retry returns file records instead of the initial path strings.
    retry = {
        "text": "Compare",
        "files": [{"path": str(image)}, {"path": str(video)}],
    }
    history = [_user_turn("Earlier", "old.mov"), {"role": "assistant", "content": "OK"}]
    assert chat(retry, history) == "ok"
    assert captured[0][0]["content"] == "Earlier " + gradio_app.OMITTED_MEDIA_NOTE
    assert captured[0][-1]["content"] == [
        {"type": "text", "text": "Compare"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,aW1hZ2U="}},
        {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,dmlkZW8="}},
    ]


def test_unavailable_retry_uploads_require_reattachment(monkeypatch, tmp_path):
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    monkeypatch.setenv("GRADIO_TEMP_DIR", str(uploads))
    outside = tmp_path / "private.png"
    outside.write_bytes(b"private")
    link = uploads / "link.png"
    link.symlink_to(outside)
    non_media = uploads / "notes.txt"
    non_media.write_text("private")
    captured = []
    chat = _video_chat_fn(monkeypatch, captured)
    for file in (
        {},
        {"path": str(outside)},
        {"path": str(link)},
        {"path": str(non_media)},
        {"path": str(uploads / "gone.png")},
    ):
        result = chat({"text": "Retry", "files": [file]}, [])
        assert "reattach" in result.lower()
        assert str(tmp_path) not in result
    assert captured == []


def test_legacy_history_pairs_preserve_text_and_omit_paths(monkeypatch):
    captured = []
    chat_fn = _video_chat_fn(monkeypatch, captured)
    chat_fn("Follow up", [(("clip.mov",), None), ("Question", "Answer")])
    assert [m["content"] for m in captured[0]["messages"]] == [
        gradio_app.OMITTED_MEDIA_NOTE,
        "Question",
        "Answer",
        "Follow up",
    ]


@pytest.mark.parametrize(
    "content, has_media",
    [
        (
            [
                {"type": "file", "file": {"path": "a.mov"}},
                {"type": "text", "text": "x"},
            ],
            True,
        ),
        ([{"type": "text", "text": "x"}], False),
        ({"path": "a.png"}, True),  # Gradio 4/5 file message
        (("a.png", None), True),  # Gradio 4 tuple
        ("plain text", False),
        ([{"path": "a.png"}, "caption"], True),
    ],
)
def test_history_message_has_media_shapes(content, has_media):
    assert gradio_app._history_message_has_media(content) is has_media


def test_file_message_path_never_reaches_the_prompt(monkeypatch):
    captured = []
    chat_fn = _video_chat_fn(monkeypatch, captured)
    chat_fn(
        {"text": "Follow up", "files": []},
        history=[
            {"role": "user", "content": {"path": "gradio/example-name.mov"}},
            {"role": "assistant", "content": "ok"},
        ],
    )
    sent = str(captured[0]["messages"])
    assert "example-name" not in sent
    assert gradio_app.OMITTED_MEDIA_NOTE in sent


def test_main_text_only_uses_configured_served_model_name(monkeypatch):
    captured = {}

    def fake_post(url, json, timeout):
        captured["url"] = url
        captured["json"] = json
        captured["timeout"] = timeout
        return DummyResponse("ok")

    class FakeChatInterface:
        def __init__(self, fn, **kwargs):
            self.fn = fn

        def launch(self, server_port, share):
            captured["server_port"] = server_port
            captured["share"] = share
            captured["chat_output"] = self.fn("hello", [])

    monkeypatch.setattr(gradio_app.requests, "post", fake_post)
    monkeypatch.setattr(gradio_app.gr, "ChatInterface", FakeChatInterface)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "vllm-mlx-chat",
            "--text-only",
            "--served-model-name",
            "my-served-model",
        ],
    )

    gradio_app.main()

    assert captured["chat_output"] == "ok"
    assert captured["json"]["model"] == "my-served-model"
