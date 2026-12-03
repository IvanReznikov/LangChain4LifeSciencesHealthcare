"""
LangGraph LifeScienceBench — Hugging Face integration tools.
Three access modes, cheapest first:
  1. Hub/Datasets REST APIs   — public, no token (model discovery, data previews)
  2. Inference Providers      — needs HF_TOKEN in .env (free tier, then pay-as-you-go)
  3. GPU Spaces as APIs       — gradio_client calls a Space instead of cloning heavy repos
"""

import json
import re
from typing import Any

from .registry import ToolMeta, register_tool
from ._http import get_json, error_result
from ..config import get_secret


def _result(tool: str) -> dict[str, Any]:
    return {"tool": tool, "status": "abstain", "summary": "", "data": {}, "warnings": []}


# ── Hub model discovery ────────────────────────────────────────
def _hf_model_search(search: str = "", limit: int = 8, pipeline_filter: str = "", **kwargs) -> dict[str, Any]:
    """Search Hugging Face Hub for life-science models (protein LMs, folding, ADMET...)."""
    result = _result("hf_model_search")
    query = search or (kwargs.get("question") or "").strip()
    if not query:
        result["summary"] = "Provide a search term (e.g. 'esm protein', 'boltz', 'admet', 'scgpt')."
        return result

    try:
        params = {"search": query, "limit": str(min(int(limit), 30)), "sort": "downloads", "direction": "-1"}
        if pipeline_filter:
            params["pipeline_tag"] = pipeline_filter
        models = get_json("https://huggingface.co/api/models", params=params)
        out = []
        for m in models[: int(limit)]:
            out.append({
                "id": m.get("id"),
                "downloads": m.get("downloads"),
                "likes": m.get("likes"),
                "pipeline_tag": m.get("pipeline_tag"),
                "library": m.get("library_name") or "",
                "last_modified": (m.get("lastModified") or "")[:10],
                "inference_providers": bool(m.get("inferenceProviderMapping")),
                "url": f"https://huggingface.co/{m.get('id')}",
            })
        result["data"] = {"query": query, "n_hits": len(out), "models": out}
        result["status"] = "success" if out else "none"
        top = f"{out[0]['id']} ({out[0]['downloads']} downloads)" if out else "-"
        result["summary"] = f"HF Hub '{query}': {len(out)} model(s); top by downloads: {top}"
    except Exception as e:
        return error_result("hf_model_search", e)

    return result


register_tool(
    ToolMeta(
        name="hf_model_search",
        description="Search Hugging Face Hub for life-science models: downloads, likes, pipeline tags, whether serverless inference is deployed. No token needed.",
        domain="infra",
        requires_input=["search"],
        produces="evidence",
        func=_hf_model_search,
    )
)


# ── Dataset row preview ────────────────────────────────────────
def _hf_dataset_preview(dataset: str = "", config: str = "", split: str = "train", offset: int = 0, n_rows: int = 5, **kwargs) -> dict[str, Any]:
    """Preview rows of any Hugging Face dataset without downloading it."""
    result = _result("hf_dataset_preview")
    ds = (dataset or (kwargs.get("question") or "").strip()).strip()
    if "/" not in ds:
        result["summary"] = (
            "Provide a dataset id like 'qiaojin/PubMedQA' (config/split optional, "
            "e.g. config='pqa_artificial')."
        )
        return result

    try:
        info = get_json(
            "https://datasets-server.huggingface.co/info",
            params={"dataset": ds},
        )
        cfgs = list((info.get("dataset_info", {}) or {}).keys())
        cfg = config or (cfgs[0] if cfgs else "default")

        rows = get_json(
            "https://datasets-server.huggingface.co/rows",
            params={"dataset": ds, "config": cfg, "split": split, "offset": str(offset), "length": str(min(n_rows, 20))},
        )
        cols = [f["name"] for f in rows.get("features", [])]
        sample_rows = []
        for r in rows.get("rows", []):
            flat = {}
            for k, v in r.get("row", {}).items():
                sval = v if isinstance(v, (int, float)) else str(v)[:180]
                flat[k] = sval
            sample_rows.append(flat)

        splits = list(((info.get("dataset_info", {}) or {}).get(cfg, {}) or {}).get("splits", {}).keys())
        num_examples = ((info.get("dataset_info", {}) or {}).get(cfg, {}) or {}).get("splits", {}).get(split, {}).get("num_examples")

        result["data"] = {
            "dataset": ds,
            "config_used": cfg,
            "configs_available": cfgs,
            "splits_available": splits,
            "num_examples_in_split": num_examples,
            "columns": cols,
            "sample_rows": sample_rows,
        }
        result["status"] = "success"
        result["summary"] = (
            f"HF dataset [{ds}|{cfg}|{split}]: {num_examples if num_examples is not None else '?'} examples, "
            f"{len(cols)} columns ({', '.join(cols[:6])})"
        )
    except Exception as e:
        return error_result("hf_dataset_preview", e)

    return result


register_tool(
    ToolMeta(
        name="hf_dataset_preview",
        description="Preview rows/columns/splits of any Hugging Face life-science dataset (PubMedQA, ChemProt...) via datasets-server API without downloading.",
        domain="infra",
        requires_input=["dataset"],
        produces="artifact",
        func=_hf_dataset_preview,
    )
)


# ── Inference Providers (needs HF_TOKEN) ───────────────────────
def _hf_inference_run(prompt: str = "", model: str = "", system: str = "", max_tokens: int = 512, **kwargs) -> dict[str, Any]:
    """Chat-completion through Hugging Face Inference Providers (OpenAI-compatible router)."""
    import requests

    result = _result("hf_inference_run")
    token = get_secret("HF_TOKEN", "")
    prompt = prompt or (kwargs.get("question") or "").strip()
    if not prompt:
        result["summary"] = "Provide a prompt for inference."
        return result
    if not token:
        result["summary"] = (
            "HF_TOKEN not configured. Add HF_TOKEN=<your token> to .env "
            "(Settings -> Access Tokens at huggingface.co). Free tier available."
        )
        result["warnings"].append("Inference Providers give free monthly credits; PRO accounts get more.")
        return result

    model = model or "meta-llama/Llama-3.1-8B-Instruct"
    try:
        messages = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": prompt}
        ]
        r = requests.post(
            "https://router.huggingface.co/v1/chat/completions",
            headers={"Authorization": f"Bearer {token}"},
            json={"model": model, "messages": messages, "max_tokens": min(int(max_tokens), 2048)},
            timeout=120,
        )
        if r.status_code != 200:
            result["status"] = "error"
            detail = ""
            try:
                detail = r.json().get("error", "")
            except Exception:
                detail = r.text[:150]
            result["summary"] = f"Inference failed ({r.status_code}) for model '{model}': {str(detail)[:200]}"
            return result

        body = r.json()
        content = body["choices"][0]["message"]["content"]
        result["data"] = {
            "model": body.get("model", model),
            "provider": body.get("provider", ""),
            "content": content,
            "usage": body.get("usage", {}),
        }
        result["status"] = "success"
        result["summary"] = f"HF inference [{body.get('model', model)}]: {content[:150]}"
    except Exception as e:
        return error_result("hf_inference_run", e)

    return result


register_tool(
    ToolMeta(
        name="hf_inference_run",
        description="Run text inference through Hugging Face Inference Providers (free tier; requires HF_TOKEN in .env). Use for biomedical LLM QA when local provider unavailable.",
        domain="infra",
        requires_input=["question"],
        produces="artifact",
        requires_llm=False,
        func=_hf_inference_run,
    )
)


# ── Spaces as APIs (heavy models without cloning repos) ────────
def _hf_space_call(space_id: str = "", payload: str = "{}", api_name: str = "", **kwargs) -> dict[str, Any]:
    """Call a Hugging Face Space's Gradio API remotely (e.g. folding/docking demos)."""
    result = _result("hf_space_call")
    space = (space_id or (kwargs.get("question") or "").strip()).strip()
    if "/" not in space:
        result["summary"] = (
            "Provide a Space id like 'username/space'. Find life-science spaces: "
            "https://huggingface.co/spaces?category=biology. Heavy engines run remotely - no repo cloning."
        )
        return result

    try:
        from gradio_client import Client

        try:
            args = json.loads(payload or "{}")
        except json.JSONDecodeError as e:
            result["status"] = "error"
            result["summary"] = f"Payload must be a JSON object of keyword args: {e}"
            return result

        client = Client(space, verbose=False)
        call_kwargs = dict(args)
        if api_name:
            call_kwargs["api_name"] = api_name
        output = client.predict(**call_kwargs)

        rendered = str(output)
        if len(rendered) > 6000:
            rendered = rendered[:6000] + "...(truncated)"

        result["data"] = {
            "space": space,
            "api_name": api_name or "default",
            "output": rendered,
        }
        result["status"] = "success"
        result["summary"] = f"Space[{space}] responded: {rendered[:130]}"
        result["warnings"].append(
            "Space outputs are experimental research results; queue times apply and APIs change per Space."
        )
    except ImportError:
        result["status"] = "error"
        result["summary"] = "gradio_client not installed. Install: pip install gradio_client"
    except Exception as e:
        msg = str(e)
        hint = ""
        if "404" in msg or "not found" in msg.lower() or "Space" in msg and "error" in msg.lower():
            hint = " Check the Space exists, is public, and exposes an API tab (api_name matches its endpoint name)."
        return error_result("hf_space_call", Exception(msg + hint))

    return result


register_tool(
    ToolMeta(
        name="hf_space_call",
        description="Call any public Hugging Face Space as an API via gradio_client: pass space_id + JSON payload (+optional api_name). Run heavy bio models remotely.",
        domain="infra",
        requires_input=["space_id"],
        produces="artifact",
        func=_hf_space_call,
    )
)
