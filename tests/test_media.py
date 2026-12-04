"""Several images, image labels, a vision budget and video on /chat and /chat/stream."""
import asyncio
import base64
import io
import json
import wave

import numpy as np
import pytest
from fastapi import HTTPException
from starlette.datastructures import UploadFile

from app import main
from app.backends.base import Media
from app.backends.vllm_backend import VLLMBackend, _request_extras
from app.config import get_settings

JPEG = b"\xff\xd8\xff\xe0" + b"jpeg-%d"
PNG = b"\x89PNG\r\n\x1a\n" + b"png"
MP4 = b"\x00\x00\x00\x18ftypmp42" + b"movie"


def jpeg(i: int) -> bytes:
    return JPEG % i


class RecordingBackend:
    """Records what each reply call was given."""

    name = "vllm"

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def describe_prompt(self, *a, **kw):
        return []

    async def stream(self, system, history, samples, instruction, max_new_tokens, user_image=None, user_text=None,
                     media=None):
        self.calls.append({"user_image": user_image, "media": media, "max_new_tokens": max_new_tokens})
        yield "ok"


@pytest.fixture
def backend():
    main.app.state.settings = get_settings()
    main.app.state.backend = b = RecordingBackend()
    main.app.state.parakeet = None
    main.SESSIONS.clear()
    return b


def _wav() -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(bytes(2) * 8000)
    return buf.getvalue()


def _files(*datas: bytes) -> list[UploadFile]:
    return [UploadFile(io.BytesIO(d), filename=f"f{i}") for i, d in enumerate(datas)]


def _chat(images=(), video=(), **form):
    kw = dict(session_id="s", instruction="look", transcribe=False, asr_engine="", llm_input="audio",
              image=_files(*images) or None, video=_files(*video) or None, max_new_tokens=None,
              image_labels="", max_soft_tokens=None, video_fps=None)
    kw.update(form)
    return asyncio.run(main.chat(audio=UploadFile(io.BytesIO(_wav()), filename="a.wav"), **kw))


def _stream(images=(), video=(), **form):
    """Run /chat/stream to the end; returns the SSE body."""
    kw = dict(session_id="s", instruction="look", transcribe=False, asr_engine="", llm_input="audio",
              image=_files(*images) or None, video=_files(*video) or None, max_new_tokens=None,
              image_labels="", max_soft_tokens=None, video_fps=None)
    kw.update(form)

    async def run():
        resp = await main.chat_stream(audio=UploadFile(io.BytesIO(_wav()), filename="a.wav"), **kw)
        return b"".join([c if isinstance(c, bytes) else c.encode() async for c in resp.body_iterator])
    return asyncio.run(run())


# --- defaults: nothing new asked for, nothing changes -------------------------------

def test_no_image_no_media(backend):
    _chat()
    assert backend.calls == [{"user_image": None, "media": None, "max_new_tokens": 256}]


def test_single_image_takes_the_old_path(backend):
    _chat(images=[jpeg(1)])
    _stream(images=[jpeg(1)])
    for call in backend.calls:
        assert call["user_image"] == jpeg(1) and call["media"] is None
    assert main.SESSIONS["s"][0].image == jpeg(1)


def test_vllm_messages_unchanged_for_one_image():
    b = VLLMBackend(get_settings())
    audio = np.zeros(1600, np.float32)
    old = b._build_messages("sys", [], audio, "look", jpeg(1))
    assert [p["type"] for p in old[-1]["content"]] == ["text", "image_url", "input_audio"]
    assert b._build_messages("sys", [], audio, "look", jpeg(1), media=None) == old
    assert _request_extras(None) == {}


# --- several images with labels ----------------------------------------------------

def test_images_reach_backend_in_order_with_labels(backend):
    imgs = [jpeg(i) for i in range(5)]
    labels = ["-4s", "-3s", "-2s", "-1s", "now"]
    _chat(images=imgs, image_labels=json.dumps(labels))
    _stream(images=imgs, image_labels=json.dumps(labels))
    for call in backend.calls:
        media = call["media"]
        assert media.images == imgs and media.labels == labels
        assert call["user_image"] == imgs[0]


def test_vllm_puts_each_label_before_its_image_and_audio_last():
    b = VLLMBackend(get_settings())
    media = Media(images=[jpeg(1), PNG], labels=["-2.5s", "now"])
    content = b._build_messages("sys", [], np.zeros(1600, np.float32), "what changed?", media=media)[-1]["content"]
    assert [p["type"] for p in content] == ["text", "text", "image_url", "text", "image_url", "input_audio"]
    assert [p["text"] for p in content if p["type"] == "text"] == ["what changed?", "-2.5s", "now"]
    urls = [p["image_url"]["url"] for p in content if p["type"] == "image_url"]
    assert urls[0] == "data:image/jpeg;base64," + base64.b64encode(jpeg(1)).decode()
    assert urls[1].startswith("data:image/png;base64,")
    desc = b.describe_prompt("sys", [], np.zeros(1600, np.float32), "what changed?", media=media)
    assert desc[-1]["content"] == "what changed? -2.5s [image] now [image] [audio 0.1s]"


def test_several_images_without_labels(backend):
    _chat(images=[jpeg(1), jpeg(2)])
    media = backend.calls[0]["media"]
    assert media.images == [jpeg(1), jpeg(2)] and media.labels is None


@pytest.mark.parametrize("labels, n, msg", [
    ('["a"]', 2, "1 entries for 2 images"),
    ('"now"', 1, "JSON list of strings"),
    ("[1, 2]", 2, "JSON list of strings"),
    ("not json", 1, "JSON list of strings"),
    (json.dumps(["x" * 65]), 1, "at most 64"),
])
def test_bad_labels_are_refused(backend, labels, n, msg):
    with pytest.raises(HTTPException) as e:
        _chat(images=[jpeg(i) for i in range(n)], image_labels=labels)
    assert e.value.status_code == 400 and msg in e.value.detail
    assert backend.calls == []


def test_image_count_is_capped(backend):
    _chat(images=[jpeg(i) for i in range(32)])
    assert len(backend.calls[0]["media"].images) == 32
    with pytest.raises(HTTPException) as e:
        _chat(images=[jpeg(i) for i in range(33)])
    assert e.value.status_code == 400 and "at most 32 images" in e.value.detail


# --- vision budget -------------------------------------------------------------------

@pytest.mark.parametrize("budget", [70, 140, 280, 560, 1120])
def test_max_soft_tokens_passes_through(backend, budget):
    _chat(images=[jpeg(1)], max_soft_tokens=budget)
    media = backend.calls[0]["media"]
    assert media.max_soft_tokens == budget and media.images == [jpeg(1)]
    assert _request_extras(media) == {"mm_processor_kwargs": {"max_soft_tokens": budget}}


@pytest.mark.parametrize("budget", [0, 69, 300, 2240, -70])
def test_max_soft_tokens_is_validated(backend, budget):
    with pytest.raises(HTTPException) as e:
        _chat(images=[jpeg(1)], max_soft_tokens=budget)
    assert e.value.status_code == 400 and "max_soft_tokens must be one of" in e.value.detail


def test_vllm_request_carries_extras_only_when_asked():
    b = VLLMBackend(get_settings())
    b._discovered = True
    seen: list[dict] = []

    class _Resp:
        def __aiter__(self):
            return self

        async def __anext__(self):
            raise StopAsyncIteration

        async def close(self):
            pass

    async def create(**kw):
        seen.append(kw)
        return _Resp()

    b.client.chat.completions.create = create

    async def run(**kw):
        async for _ in b.stream("sys", [], np.zeros(1600, np.float32), "look", 256, **kw):
            pass
    asyncio.run(run(user_image=jpeg(1)))
    asyncio.run(run(media=Media(images=[jpeg(1)], max_soft_tokens=560)))
    assert "extra_body" not in seen[0]
    assert seen[1]["extra_body"] == {"mm_processor_kwargs": {"max_soft_tokens": 560}}


# --- video ---------------------------------------------------------------------------

def test_video_file(backend):
    _chat(video=[MP4])
    media = backend.calls[0]["media"]
    assert media.video == MP4 and media.video_frames == [] and media.images == []
    b = VLLMBackend(get_settings())
    content = b._build_messages("sys", [], np.zeros(1600, np.float32), "look", media=media)[-1]["content"]
    assert [p["type"] for p in content] == ["text", "video_url", "input_audio"]
    assert content[1]["video_url"]["url"] == "data:video/mp4;base64," + base64.b64encode(MP4).decode()
    assert _request_extras(media) == {}


def test_video_as_jpeg_frames(backend):
    frames = [jpeg(i) for i in range(4)]
    _chat(images=[PNG], video=frames, video_fps=2.0)
    media = backend.calls[0]["media"]
    assert media.video_frames == frames and media.video is None and media.video_fps == 2.0
    b = VLLMBackend(get_settings())
    content = b._build_messages("sys", [], np.zeros(1600, np.float32), "look", media=media)[-1]["content"]
    assert [p["type"] for p in content] == ["text", "image_url", "video_url", "input_audio"]
    url = content[2]["video_url"]["url"]
    assert url == "data:video/jpeg;base64," + ",".join(base64.b64encode(f).decode() for f in frames)
    assert _request_extras(media) == {"media_io_kwargs": {"video": {"fps": 2.0}}}


@pytest.mark.parametrize("video, form, msg", [
    ([MP4, MP4], {}, "one video file or a list of JPEG frames"),
    ([jpeg(i) for i in range(33)], {}, "at most 32 video frames"),
    ([jpeg(1)], {"video_fps": 0.0}, "video_fps"),
])
def test_bad_video_is_refused(backend, video, form, msg):
    with pytest.raises(HTTPException) as e:
        _chat(video=video, **form)
    assert e.value.status_code == 400 and msg in e.value.detail


def test_vllm_only_fields_refused_on_transformers(backend):
    backend.name = "transformers"
    for form in ({"video": [MP4]}, {"max_soft_tokens": 280, "images": [jpeg(1)]}):
        with pytest.raises(HTTPException) as e:
            _chat(**form)
        assert e.value.status_code == 400 and "BACKEND=vllm" in e.value.detail
    _chat(images=[jpeg(1), jpeg(2)], image_labels='["a", "b"]')   # several images are fine there
    assert backend.calls[0]["media"].labels == ["a", "b"]


def test_transformers_messages_put_labels_before_images():
    from app.backends.transformers_backend import TransformersBackend
    msgs = TransformersBackend._build_messages(
        TransformersBackend, "sys", [], {}, "u.wav", "look", user_images=[("-1s", "a.jpg"), (None, "b.jpg")])
    assert msgs[-1]["content"] == [
        {"type": "text", "text": "look"},
        {"type": "text", "text": "-1s"}, {"type": "image", "image": "a.jpg"},
        {"type": "image", "image": "b.jpg"},
        {"type": "audio", "audio": "u.wav"},
    ]


# --- through FastAPI's form parsing (repeated fields) ------------------------------

def test_http_form_parsing(backend):
    from fastapi.testclient import TestClient
    client = TestClient(main.app)
    wav = ("a.wav", _wav(), "audio/wav")

    r = client.post("/chat", files={"audio": wav})                       # no image
    assert r.status_code == 200
    r = client.post("/chat", files=[("audio", wav), ("image", ("a.jpg", jpeg(1), "image/jpeg"))])
    assert r.status_code == 200                                           # one image
    r = client.post("/chat", data={"image_labels": '["-1s", "now"]', "max_soft_tokens": "140"},
                    files=[("audio", wav), ("image", ("a.jpg", jpeg(1), "image/jpeg")),
                           ("image", ("b.jpg", jpeg(2), "image/jpeg"))])
    assert r.status_code == 200
    r = client.post("/chat/stream", data={"video_fps": "4"},
                    files=[("audio", wav)] + [("video", (f"{i}.jpg", jpeg(i), "image/jpeg")) for i in range(3)])
    assert r.status_code == 200 and "event: done" in r.text
    r = client.post("/chat", data={"max_soft_tokens": "300"}, files={"audio": wav})
    assert r.status_code == 400

    none, one, two, frames = backend.calls
    assert none["user_image"] is None and none["media"] is None
    assert one["user_image"] == jpeg(1) and one["media"] is None
    assert two["media"].images == [jpeg(1), jpeg(2)] and two["media"].labels == ["-1s", "now"]
    assert two["media"].max_soft_tokens == 140
    assert frames["media"].video_frames == [jpeg(i) for i in range(3)] and frames["media"].video_fps == 4.0
