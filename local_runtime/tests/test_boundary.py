"""Tests for local companion runtime origin and loopback boundaries."""

from local_runtime.configuration.settings import LocalRuntimeSettings
from local_runtime.service.boundary import is_allowed_local_origin, is_loopback_bind_host


def test_local_runtime_allows_only_configured_loopback_origins() -> None:
    settings = LocalRuntimeSettings()
    assert is_allowed_local_origin("http://localhost:3000", settings.origin_list) is True
    assert is_allowed_local_origin("http://127.0.0.1:3000/", settings.origin_list) is True
    assert is_allowed_local_origin("https://evil.example.com", settings.origin_list) is False
    assert is_allowed_local_origin(None, settings.origin_list) is False


def test_local_runtime_loopback_bind_check() -> None:
    assert is_loopback_bind_host("127.0.0.1") is True
    assert is_loopback_bind_host("localhost") is True
    assert is_loopback_bind_host("0.0.0.0") is False
