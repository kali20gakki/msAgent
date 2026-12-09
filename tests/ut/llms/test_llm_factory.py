#!/usr/bin/python3
# -------------------------------------------------------------------------
# This file is part of the MindStudio project.
# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
#
# MindStudio is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#
#          http://license.coscl.org.cn/MulanPSL2
#
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
# -------------------------------------------------------------------------

from __future__ import annotations

from types import SimpleNamespace

import pytest

from msagent.configs import LLMConfig
from msagent.llms.factory import LLMFactory


def test_llm_factory_maps_gemini_to_google_provider(
    monkeypatch,
) -> None:
    captured: dict[str, object] = {}

    def fake_init_chat_model(model_name: str, **kwargs):
        captured["model_name"] = model_name
        captured["kwargs"] = kwargs
        return SimpleNamespace(model_name=model_name, kwargs=kwargs)

    monkeypatch.setattr("msagent.llms.factory.init_chat_model", fake_init_chat_model)

    config = LLMConfig.model_validate(
        {
            "provider": "gemini",
            "model": "gemini-2.5-pro",
            "alias": "default",
            "max_tokens": 0,
            "temperature": 0.2,
            "streaming": True,
            "request_timeout_seconds": 66,
        }
    )

    model = LLMFactory().create(config)

    assert model.model_name == "google_genai:gemini-2.5-pro"
    assert captured["kwargs"]["timeout"] == 66


def test_llm_factory_injects_openai_timeout_and_stream_usage(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_init_chat_model(model_name: str, **kwargs):
        captured["model_name"] = model_name
        captured["kwargs"] = kwargs
        return SimpleNamespace(model_name=model_name, kwargs=kwargs)

    monkeypatch.setattr("msagent.llms.factory.init_chat_model", fake_init_chat_model)

    config = LLMConfig(
        provider="openai",
        model="gpt-5.4",
        alias="default",
        max_tokens=2048,
        temperature=0.1,
        streaming=True,
        request_timeout_seconds=120,
    )

    LLMFactory().create(config)

    assert captured["model_name"] == "openai:gpt-5.4"
    assert captured["kwargs"]["timeout"] == 120
    assert captured["kwargs"]["stream_usage"] is True
    assert captured["kwargs"]["use_responses_api"] is True
    assert captured["kwargs"]["max_tokens"] == 2048


def test_llm_factory_applies_openai_reasoning_content_patch(monkeypatch) -> None:
    called = False

    def fake_patch() -> None:
        nonlocal called
        called = True

    def fake_init_chat_model(model_name: str, **kwargs):
        return SimpleNamespace(model_name=model_name, kwargs=kwargs)

    monkeypatch.setattr("msagent.llms.factory.patch_chat_openai_reasoning_content_support", fake_patch)
    monkeypatch.setattr("msagent.llms.factory.init_chat_model", fake_init_chat_model)

    config = LLMConfig(
        provider="openai",
        model="deepseek-v4-flash",
        alias="default",
        base_url="https://api.deepseek.com/v1",
        max_tokens=0,
        temperature=0.1,
        streaming=True,
        request_timeout_seconds=120,
    )

    LLMFactory().create(config)

    assert called is True


def test_llm_factory_disables_responses_api_for_openai_compatible_endpoint(
    monkeypatch,
) -> None:
    captured: dict[str, object] = {}

    def fake_init_chat_model(model_name: str, **kwargs):
        captured["model_name"] = model_name
        captured["kwargs"] = kwargs
        return SimpleNamespace(model_name=model_name, kwargs=kwargs)

    monkeypatch.setattr("msagent.llms.factory.init_chat_model", fake_init_chat_model)

    config = LLMConfig(
        provider="openai",
        model="deepseek-chat",
        alias="default",
        base_url="https://api.deepseek.com/v1",
        max_tokens=0,
        temperature=0.1,
        streaming=True,
        request_timeout_seconds=120,
    )

    LLMFactory().create(config)

    assert captured["model_name"] == "openai:deepseek-chat"
    assert captured["kwargs"]["base_url"] == "https://api.deepseek.com/v1"
    assert captured["kwargs"]["use_responses_api"] is False
    assert captured["kwargs"]["stream_usage"] is True


@pytest.mark.parametrize(
    ("base_url", "use_responses_api"),
    [
        ("https://gateway.example/v1", True),
        ("https://api.openai.com/v1", False),
    ],
)
def test_llm_factory_preserves_explicit_responses_api_setting(
    monkeypatch,
    base_url: str,
    use_responses_api: bool,
) -> None:
    captured: dict[str, object] = {}

    def fake_init_chat_model(model_name: str, **kwargs):
        captured["model_name"] = model_name
        captured["kwargs"] = kwargs
        return SimpleNamespace(model_name=model_name, kwargs=kwargs)

    monkeypatch.setattr("msagent.llms.factory.init_chat_model", fake_init_chat_model)

    config = LLMConfig(
        provider="openai",
        model="gpt-5.4",
        alias="default",
        base_url=base_url,
        max_tokens=0,
        temperature=0.1,
        streaming=True,
        request_timeout_seconds=120,
        params={"use_responses_api": use_responses_api},
    )

    LLMFactory().create(config)

    assert captured["kwargs"]["use_responses_api"] is use_responses_api


def test_llm_factory_preserves_deepseek_base_url_without_v1(
    monkeypatch,
) -> None:
    captured: dict[str, object] = {}

    def fake_init_chat_model(model_name: str, **kwargs):
        captured["model_name"] = model_name
        captured["kwargs"] = kwargs
        return SimpleNamespace(model_name=model_name, kwargs=kwargs)

    monkeypatch.setattr("msagent.llms.factory.init_chat_model", fake_init_chat_model)

    config = LLMConfig(
        provider="openai",
        model="deepseek-chat",
        alias="default",
        base_url="https://api.deepseek.com",
        max_tokens=0,
        temperature=0.1,
        streaming=True,
        request_timeout_seconds=120,
    )

    LLMFactory().create(config)

    assert captured["kwargs"]["base_url"] == "https://api.deepseek.com"
    assert captured["kwargs"]["use_responses_api"] is False


def test_llm_factory_applies_retry_override_kwargs(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_init_chat_model(model_name: str, **kwargs):
        captured["model_name"] = model_name
        captured["kwargs"] = kwargs
        return SimpleNamespace(model_name=model_name, kwargs=kwargs)

    monkeypatch.setattr("msagent.llms.factory.init_chat_model", fake_init_chat_model)

    config = LLMConfig(
        provider="openai",
        model="gpt-5.4",
        alias="default",
        max_tokens=0,
        temperature=0.1,
        streaming=True,
        request_timeout_seconds=120,
    )

    LLMFactory().create(config, max_retries=7, timeout_seconds=45)

    assert captured["model_name"] == "openai:gpt-5.4"
    assert captured["kwargs"]["max_retries"] == 7
    assert captured["kwargs"]["timeout"] == 45


def test_llm_factory_delegates_transport_to_langchain_for_custom_openai_endpoint(
    monkeypatch,
) -> None:
    captured: dict[str, object] = {}

    def fake_init_chat_model(model_name: str, **kwargs):
        captured["model_name"] = model_name
        captured["kwargs"] = kwargs
        return SimpleNamespace(model_name=model_name, kwargs=kwargs)

    monkeypatch.setattr("msagent.llms.factory.init_chat_model", fake_init_chat_model)

    config = LLMConfig(
        provider="openai",
        model="gpt-5.4",
        alias="default",
        base_url="https://gmn.chuangzuoli.com/v1",
        max_tokens=0,
        temperature=0.1,
        streaming=True,
        request_timeout_seconds=120,
    )

    LLMFactory().create(config)

    kwargs = captured["kwargs"]
    assert kwargs["base_url"] == "https://gmn.chuangzuoli.com/v1"
    assert "http_client" not in kwargs
    assert "http_async_client" not in kwargs


def test_llm_factory_ignores_legacy_transport_options(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_init_chat_model(model_name: str, **kwargs):
        captured["model_name"] = model_name
        captured["kwargs"] = kwargs
        return SimpleNamespace(model_name=model_name, kwargs=kwargs)

    monkeypatch.setattr("msagent.llms.factory.init_chat_model", fake_init_chat_model)
    config = LLMConfig.model_validate(
        {
            "provider": "openai",
            "model": "gpt-5.4",
            "max_tokens": 0,
            "temperature": 0.1,
            "trust_env": False,
            "verify": False,
            "http2": True,
        }
    )

    LLMFactory().create(config)

    assert "trust_env" not in config.model_dump()
    assert "verify" not in config.model_dump()
    assert "http2" not in config.model_dump()
    assert "http_client" not in captured["kwargs"]
    assert "http_async_client" not in captured["kwargs"]


def test_llm_factory_forwards_extra_params(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_init_chat_model(model_name: str, **kwargs):
        captured["model_name"] = model_name
        captured["kwargs"] = kwargs
        return SimpleNamespace(model_name=model_name, kwargs=kwargs)

    monkeypatch.setattr("msagent.llms.factory.init_chat_model", fake_init_chat_model)

    config = LLMConfig(
        provider="openai",
        model="gpt-5.4",
        alias="default",
        max_tokens=0,
        temperature=0.1,
        streaming=True,
        request_timeout_seconds=120,
        params={"openai_proxy": "http://127.0.0.1:7890", "foo": "bar"},
    )

    LLMFactory().create(config)

    kwargs = captured["kwargs"]
    assert kwargs["openai_proxy"] == "http://127.0.0.1:7890"
    assert kwargs["foo"] == "bar"


def test_llm_factory_uses_default_env_api_key_for_anthropic(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_init_chat_model(model_name: str, **kwargs):
        captured["model_name"] = model_name
        captured["kwargs"] = kwargs
        return SimpleNamespace(model_name=model_name, kwargs=kwargs)

    monkeypatch.setattr("msagent.llms.factory.init_chat_model", fake_init_chat_model)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "anthropic-key")

    config = LLMConfig(
        provider="anthropic",
        model="claude-sonnet-4-5",
        alias="default",
        base_url="https://anthropic-proxy.example.com",
        max_tokens=0,
        temperature=0.1,
        streaming=True,
        request_timeout_seconds=120,
    )

    LLMFactory().create(config)

    kwargs = captured["kwargs"]
    assert kwargs["api_key"] == "anthropic-key"
    assert kwargs["anthropic_api_key"] == "anthropic-key"
    assert kwargs["base_url"] == "https://anthropic-proxy.example.com"
    assert kwargs["anthropic_api_url"] == "https://anthropic-proxy.example.com"


def test_llm_factory_uses_default_env_api_key_for_gemini(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_init_chat_model(model_name: str, **kwargs):
        captured["model_name"] = model_name
        captured["kwargs"] = kwargs
        return SimpleNamespace(model_name=model_name, kwargs=kwargs)

    monkeypatch.setattr("msagent.llms.factory.init_chat_model", fake_init_chat_model)
    monkeypatch.setenv("GOOGLE_API_KEY", "google-key")

    config = LLMConfig(
        provider="gemini",
        model="gemini-2.5-pro",
        alias="default",
        base_url="https://generativelanguage.googleapis.com",
        max_tokens=0,
        temperature=0.1,
        streaming=True,
        request_timeout_seconds=120,
    )

    LLMFactory().create(config)

    kwargs = captured["kwargs"]
    assert captured["model_name"] == "google_genai:gemini-2.5-pro"
    assert kwargs["api_key"] == "google-key"
    assert kwargs["google_api_key"] == "google-key"
    assert kwargs["base_url"] == "https://generativelanguage.googleapis.com"
