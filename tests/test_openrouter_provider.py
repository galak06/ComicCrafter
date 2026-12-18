"""Every OpenRouter image and vision request for a Google model is locked to Google (no fallback host). No network."""

import base64
from types import SimpleNamespace

import pytest

from generation import openrouter_image_client, vision_client
from generation.openrouter_provider import provider_pin

GOOGLE = {"only": ["google-ai-studio", "google-vertex"], "allow_fallbacks": False}
PNG = "data:image/png;base64," + base64.b64encode(b"png").decode()


@pytest.fixture
def posts(monkeypatch):
    sent = []

    def fake_post(url, headers=None, json=None, timeout=None):
        sent.append(json)
        message = {"images": [{"image_url": {"url": PNG}}], "content": '{"ok": true}'}
        return SimpleNamespace(raise_for_status=lambda: None,
                               json=lambda: {"usage": {"cost": 0.01}, "choices": [{"message": message}]})

    for module in (openrouter_image_client, vision_client):
        monkeypatch.setattr(module.requests, "post", fake_post)
    monkeypatch.delenv("OPENROUTER_IMAGE_MODEL", raising=False)
    monkeypatch.delenv("OPENROUTER_VISION_MODEL", raising=False)
    return sent


def test_pin_is_google_only_for_google_models():
    assert provider_pin("google/gemini-3.1-flash-image") == GOOGLE
    assert provider_pin("x-ai/grok-4.3") is None


def test_image_requests_are_locked_to_google(posts):
    openrouter_image_client.OpenRouterImageClient(api_key="k").generate_image("a cat", aspect_ratio="3:4")
    openrouter_image_client.OpenRouterImageClient(api_key="k", model="google/gemini-3.1-flash-image").generate_image("a cat")
    assert [p["model"] for p in posts] == ["google/gemini-3.1-flash-lite-image", "google/gemini-3.1-flash-image"]
    assert all(p["provider"] == GOOGLE for p in posts)


def test_vision_and_art_review_requests_are_locked_to_google(posts):
    client = vision_client.VisionClient(api_key="k")
    client.ask_json("check", image="data:image/jpeg;base64,eA==")
    client.ask_art_json("review", image="data:image/jpeg;base64,eA==")
    assert [p["model"] for p in posts] == ["google/gemini-3.1-flash-lite", "google/gemini-3.8-flash"]
    assert all(p["provider"] == GOOGLE for p in posts)


def test_a_non_google_override_is_sent_without_a_google_pin(posts, monkeypatch):
    monkeypatch.setenv("OPENROUTER_IMAGE_MODEL", "black-forest-labs/flux-2")
    openrouter_image_client.OpenRouterImageClient(api_key="k").generate_image("a cat")
    assert "provider" not in posts[0]
