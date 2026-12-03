"""Shared fixtures/helpers for LifeScienceBench tool tests."""

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ALLOWED_STATUS = {"success", "none", "abstain", "review_required", "error", "blocked"}

# LLM provider env vars read by langgraph_app/config.py (keys, provider, tokens).
LLM_ENV_VARS = (
    "DEEPSEEK_API_KEY",
    "LC4LSH_LLM_PROVIDER",
    "LC4LSH_OPENAI_API_KEY",
    "OPENAI_API_KEY",
    "LC4LSH_OPENAI_BASE_URL",
    "OPENAI_BASE_URL",
    "LC4LSH_GROQ_API_KEY",
    "GROQ_API_KEY",
    "LC4LSH_ANTHROPIC_API_KEY",
    "ANTHROPIC_API_KEY",
    "OLLAMA_BASE_URL",
    "LC4LSH_OLLAMA_MODEL",
    "HF_TOKEN",
)


@pytest.fixture(autouse=True)
def offline_llm_env(request, monkeypatch):
    """Strip LLM provider env vars unless the test is `live` or LSB_LIVE_LLM=1 is set.

    config.py snapshots these vars into module attributes at import time, so
    patch the attributes too — get_llm_status() reads them on every call.
    """
    if request.node.get_closest_marker("live") or os.environ.get("LSB_LIVE_LLM") == "1":
        yield
        return

    for var in LLM_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    import langgraph_app.config as config

    for attr in (
        "DEEPSEEK_API_KEY",
        "OPENAI_API_KEY",
        "GROQ_API_KEY",
        "ANTHROPIC_API_KEY",
        "HF_TOKEN",
    ):
        monkeypatch.setattr(config, attr, "", raising=False)
    monkeypatch.setattr(config, "LLM_PROVIDER", "openai", raising=False)
    yield


def assert_schema(res: dict, expect_status=None, tool_name=None):
    """Every bench tool must return the standard envelope."""
    assert isinstance(res, dict), f"{tool_name}: result is not a dict"
    for key in ("tool", "status", "summary", "data", "warnings"):
        assert key in res, f"{tool_name}: missing '{key}' in result"
    assert res["status"] in ALLOWED_STATUS, f"{tool_name}: bad status {res['status']}"
    if expect_status is not None:
        if isinstance(expect_status, (set, frozenset)):
            assert res["status"] in expect_status, (
                f"{tool_name}: status={res['status']} expected {expect_status}; "
                f"summary={res.get('summary')!r}"
            )
        else:
            assert res["status"] == expect_status, (
                f"{tool_name}: status={res['status']} expected {expect_status}; "
                f"summary={res.get('summary')!r}"
            )
    return res


@pytest.fixture(scope="session")
def dna_template():
    return (
        "ACGTAGCTTATCGGATCCAAGCTTGCATGCCTGCAGGTCGACTCTAGAGGATCCCCGGGTACCGAGCTCGAATTC"
        "GCCGCCATGGCCCCTGTGGATGCGCCTCCTGCCCCTGCTGGCGCTGCTGGCCCTCTGGGGACCTGACCCAGCCG"
        "CCTCCTGTTCCTGCTGCTGCTGGCTGCTGCCACCATGGCTTCCGTGTTTCAGTGTTTGAGAACTACCTGAACAA"
    )


@pytest.fixture(scope="session")
def protein_seq():
    return "MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGET"


@pytest.fixture(scope="session")
def deg_csv():
    """300-gene synthetic count matrix; first 40 genes up-regulated 4x in treat."""
    import numpy as np

    rng = np.random.default_rng(42)
    ctrl = rng.poisson(50, (300, 3)).astype(int)
    treat = ctrl.copy()
    treat[:40] = treat[:40] * 4
    lines = ["gene,ctrl_1,ctrl_2,ctrl_3,treat_1,treat_2,treat_3"]
    for i in range(300):
        vals = list(ctrl[i]) + list(treat[i])
        lines.append(f"GENE{i}," + ",".join(str(v) for v in vals))
    return "\n".join(lines)


@pytest.fixture(scope="session")
def sc_csv():
    import numpy as np

    rng = np.random.default_rng(7)
    cells = rng.poisson(20, (60, 25)).astype(float)
    lines = ["cell," + ",".join(f"G{i}" for i in range(25))]
    for c in range(60):
        boost = 5 if c % 3 == 0 else 0
        vals = [int(v + boost if i < 8 else v) for i, v in enumerate(cells[c])]
        lines.append(f"c{c}," + ",".join(map(str, vals)))
    return "\n".join(lines)
