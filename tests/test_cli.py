import os

from cli import configure_openai_api


def test_key_is_prompted_without_echoing(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr("builtins.input", lambda _prompt: "yes")
    monkeypatch.setattr("getpass.getpass", lambda _prompt: "test-key")

    assert configure_openai_api() is True
    assert os.environ["OPENAI_API_KEY"] == "test-key"


def test_declining_key_starts_retrieval_only_mode(monkeypatch, capsys):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr("builtins.input", lambda _prompt: "no")

    assert configure_openai_api() is False
    assert "retrieval-only demo mode" in capsys.readouterr().out


def test_existing_key_can_be_declined(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "existing-test-key")
    monkeypatch.setattr("builtins.input", lambda _prompt: "no")

    assert configure_openai_api() is False
    assert "OPENAI_API_KEY" not in os.environ
