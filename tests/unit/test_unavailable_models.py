"""Unavailable advertised models should not stay selectable after a provider 404."""

from http import HTTPStatus
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from fastapi import HTTPException

from sidweave import storage
from sidweave.api import gateway as api
from sidweave.config import Settings
from sidweave.models import ModelCapability, ModelRegistry
from sidweave.models.registry import ModelInfo
from sidweave.providers import ChatCompletionRequest, ChatMessage, ProviderGateway
from sidweave.routing import RoutingEngine


@pytest.mark.parametrize(
    "status", [HTTPStatus.NOT_FOUND, HTTPStatus.TOO_MANY_REQUESTS, HTTPStatus.INTERNAL_SERVER_ERROR]
)
@pytest.mark.parametrize("provider_name", ["nvidia_nim", "openrouter"])
@pytest.mark.parametrize("routed", [False, True])
async def test_provider_failure_updates_only_missing_nim_models(
    db_engine,
    monkeypatch,
    status,
    provider_name,
    routed,
):
    monkeypatch.setattr(storage, "_default_engine", db_engine)
    settings = Settings()
    settings.provider.prefer_local = False
    settings.provider.fallback_to_cloud = False
    registry = ModelRegistry(settings)
    for name in ("nvidia/missing", "nvidia/working"):
        await registry.register_model(
            ModelInfo(
                name=name,
                provider=provider_name,
                provider_model_id=name,
                capabilities=[ModelCapability.CHAT],
            )
        )
    response = httpx.Response(status, request=httpx.Request("POST", "https://example.test/chat"))
    error = httpx.HTTPStatusError("provider failure", request=response.request, response=response)
    provider = MagicMock()
    provider.is_healthy = True
    wrapped = RuntimeError("completion failed")
    wrapped.__cause__ = error
    provider.chat_completion = AsyncMock(side_effect=wrapped)
    gateway = ProviderGateway(settings)
    gateway.providers = {provider_name: provider}
    routing = MagicMock(spec=RoutingEngine)
    routing.route = AsyncMock(
        return_value=SimpleNamespace(
            selected_model=await registry.get_model("nvidia/missing"),
        )
    )
    runtime = MagicMock()
    runtime.get_component.side_effect = {
        "model_registry": registry,
        "provider_gateway": gateway,
        "routing_engine": routing,
    }.get
    monkeypatch.setattr(api, "_runtime", runtime)
    request = ChatCompletionRequest(
        model="" if routed else "nvidia/missing",
        messages=[ChatMessage(role="user", content="Hi")],
    )
    with pytest.raises(HTTPException) as caught:
        await api.chat_completions(request)
    if status == HTTPStatus.NOT_FOUND and provider_name == "nvidia_nim":
        assert caught.value.status_code == HTTPStatus.NOT_FOUND
        assert "unavailable" in caught.value.detail
        assert [m.name for m in await registry.list_models()] == ["nvidia/working"]
        assert (await registry.get_model("nvidia/missing")).is_available is False
        assert [m.id for m in (await api.list_models()).data] == ["nvidia/working"]
        request.model = "nvidia/missing"
        with pytest.raises(HTTPException) as repeated:
            await api.chat_completions(request)
        assert repeated.value.status_code == HTTPStatus.NOT_FOUND
        provider.chat_completion.assert_awaited_once()
    else:
        assert caught.value.status_code == HTTPStatus.INTERNAL_SERVER_ERROR
        assert len(await registry.list_models()) == len(("nvidia/missing", "nvidia/working"))
