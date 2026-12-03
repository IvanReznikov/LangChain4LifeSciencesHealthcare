"""Offline-by-default guarantees, provider errors, and CLI console encoding."""

import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class TestOfflineByDefault:
    """The autouse fixture in conftest.py must strip provider config for plain tests."""

    def test_provider_env_vars_removed(self):
        for var in (
            "DEEPSEEK_API_KEY",
            "LC4LSH_LLM_PROVIDER",
            "LC4LSH_OPENAI_API_KEY",
            "OPENAI_API_KEY",
            "LC4LSH_GROQ_API_KEY",
            "GROQ_API_KEY",
            "LC4LSH_ANTHROPIC_API_KEY",
            "ANTHROPIC_API_KEY",
            "HF_TOKEN",
        ):
            assert var not in os.environ, f"{var} should be stripped by conftest"

    def test_config_module_sees_no_keys(self):
        import langgraph_app.config as config

        assert config.DEEPSEEK_API_KEY == ""
        assert config.OPENAI_API_KEY == ""
        assert config.GROQ_API_KEY == ""
        assert config.ANTHROPIC_API_KEY == ""

    def test_llm_status_reports_offline(self):
        from langgraph_app.bootstrap import get_llm_status

        assert get_llm_status()["configured"] is False

    def test_get_llm_refuses_to_build_a_model(self):
        from langgraph_app.graph import _get_llm

        with pytest.raises(RuntimeError, match="No LLM API key configured"):
            _get_llm()


class TestOptionalProviderErrors:
    def test_missing_groq_package_names_pip_command(self, monkeypatch):
        self._assert_missing_package_error(monkeypatch, "groq", "langchain_groq", "GROQ_API_KEY")

    def test_missing_anthropic_package_names_pip_command(self, monkeypatch):
        self._assert_missing_package_error(
            monkeypatch, "anthropic", "langchain_anthropic", "ANTHROPIC_API_KEY"
        )

    def test_missing_ollama_package_names_pip_command(self, monkeypatch):
        self._assert_missing_package_error(
            monkeypatch, "ollama", "langchain_ollama", "LC4LSH_LLM_PROVIDER"
        )

    def _assert_missing_package_error(self, monkeypatch, provider, module, env_hint):
        import langgraph_app.config as config
        import langgraph_app.graph as graph

        # Simulate the SDK not being installed (works whether or not it is).
        monkeypatch.setitem(sys.modules, module, None)
        monkeypatch.setattr(graph, "_llm_cache", {})
        monkeypatch.setattr(graph, "LLM_PROVIDER", provider)
        monkeypatch.setattr(config, "LLM_PROVIDER", provider)
        if provider == "groq":
            monkeypatch.setattr(config, "GROQ_API_KEY", "test-key")
        elif provider == "anthropic":
            monkeypatch.setattr(config, "ANTHROPIC_API_KEY", "test-key")

        with pytest.raises(RuntimeError) as excinfo:
            graph._get_llm()
        msg = str(excinfo.value)
        assert f"pip install langchain-{provider}" in msg
        assert env_hint in msg
        assert isinstance(excinfo.value.__cause__, ImportError)  # original cause chained


@pytest.mark.live
def test_live_marker_skips_offline_strip(monkeypatch):
    """The autouse fixture must leave the environment untouched for live tests."""
    monkeypatch.setenv("OPENAI_API_KEY", "probe-key")
    assert os.environ["OPENAI_API_KEY"] == "probe-key"


class TestCliConsoleEncoding:
    def _run_on_cp1252(self, script):
        env = {k: v for k, v in os.environ.items() if k != "PYTHONUTF8"}
        env["PYTHONIOENCODING"] = "cp1252"  # Windows console default without PYTHONUTF8
        return subprocess.run(
            [sys.executable, os.path.join(ROOT, "langgraph_app", script)],
            input=b"",
            capture_output=True,
            env=env,
            timeout=180,
        )

    def test_banner_lines_share_one_width(self):
        from langgraph_app.main import BANNER

        rows = [ln for ln in BANNER.splitlines() if ln.strip()]
        assert len(rows) >= 5
        assert len({len(ln) for ln in rows}) == 1

    def test_main_banner_survives_cp1252(self):
        proc = self._run_on_cp1252("main.py")  # interactive + EOF: banner only, no network
        assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")
        assert b"UnicodeEncodeError" not in proc.stderr

    def test_test_run_survives_cp1252(self):
        proc = self._run_on_cp1252("test_run.py")  # prints emoji-bearing final reports
        assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")
        assert b"UnicodeEncodeError" not in proc.stderr
