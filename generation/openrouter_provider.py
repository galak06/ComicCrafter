"""OpenRouter provider routing: Google models are served by Google only, never rerouted to another host."""

from typing import Dict, Optional

GOOGLE_ONLY = {"only": ["google-ai-studio", "google-vertex"], "allow_fallbacks": False}


def provider_pin(model: str) -> Optional[Dict]:
    """The `provider` field for an OpenRouter request: Google-only for google/ models, None for any other model."""
    return dict(GOOGLE_ONLY) if model.lower().startswith("google/") else None
