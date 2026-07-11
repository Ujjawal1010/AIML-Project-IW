"""Run the Impact Weaver discovery -> extraction pipeline.

Flow:
1. Call the ReAct discovery node (`ReAct_Node/agent.py`).
2. Parse its JSON output and collect each discovered URL with its `type`.
3. Pass all `{url, type}` records into `Extraction_Node/extract_1.2.py`.
4. Save the combined extraction output to
   `Extraction_Node/Extract_Node_Output_Urls.json`.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional


ROOT_DIR = Path(__file__).resolve().parent
REACT_DIR = ROOT_DIR / "ReAct_Node"
EXTRACTION_DIR = ROOT_DIR / "Extraction_Node"
AGENT_MODULE_PATH = REACT_DIR / "agent.py"
LEGACY_AGENT_MODULE_PATH = REACT_DIR / "agents.py"
EXTRACT_MODULE_PATH = EXTRACTION_DIR / "extract_1.2.py"
AGENT_OUTPUT_FILE = REACT_DIR / "React_Node_Output_Urls.json"
EXTRACT_OUTPUT_FILE = EXTRACTION_DIR / "Extract_Node_Output_Urls.json"


def _load_module(module_name: str, module_path: Path):
    if not module_path.exists():
        raise FileNotFoundError(f"Module not found: {module_path}")

    module_dir = str(module_path.parent)
    if module_dir not in sys.path:
        sys.path.insert(0, module_dir)

    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module from: {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _model_or_dict_to_dict(value: Any) -> Dict[str, Any]:
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if isinstance(value, dict):
        return value
    raise TypeError(f"Expected a Pydantic model or dict, got {type(value).__name__}.")


def _load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return payload


def run_agent(master_query: Optional[str], output_path: Path) -> Dict[str, Any]:
    module_path = AGENT_MODULE_PATH if AGENT_MODULE_PATH.exists() else LEGACY_AGENT_MODULE_PATH
    agent_module = _load_module("impact_weaver_agent", module_path)

    if not hasattr(agent_module, "run_react_discovery"):
        raise AttributeError(f"{module_path} must expose run_react_discovery().")

    kwargs = {"output_path": output_path}
    if master_query:
        kwargs["master_query"] = master_query

    discovery_output = agent_module.run_react_discovery(**kwargs)
    payload = _model_or_dict_to_dict(discovery_output)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    return payload


def load_extraction_module():
    return _load_module("impact_weaver_extract_1_2", EXTRACT_MODULE_PATH)


def parse_agent_links(agent_payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    extraction_module = load_extraction_module()
    if not hasattr(extraction_module, "links_from_agent_output"):
        raise AttributeError(f"{EXTRACT_MODULE_PATH} must expose links_from_agent_output().")
    links = extraction_module.links_from_agent_output(agent_payload)
    if not links:
        raise ValueError("Agent output did not contain any valid links with both `url` and `type`.")
    return links


async def run_extraction(
        links: List[Dict[str, Any]],
        output_path: Path,
        provider: str,
        input_format: str,
        chunk_token_threshold: int,
        overlap_rate: float,
        apply_chunking: bool,
        temperature: float,
        max_tokens: int,
) -> Dict[str, Any]:
    extraction_module = load_extraction_module()
    if not hasattr(extraction_module, "extract_many_from_links"):
        raise AttributeError(f"{EXTRACT_MODULE_PATH} must expose extract_many_from_links().")

    return await extraction_module.extract_many_from_links(
        links,
        output_path=output_path,
        provider=provider,
        input_format=input_format,
        chunk_token_threshold=chunk_token_threshold,
        overlap_rate=overlap_rate,
        apply_chunking=apply_chunking,
        temperature=temperature,
        max_tokens=max_tokens,
    )


async def run_pipeline(args: argparse.Namespace) -> Dict[str, Any]:
    agent_output_path = Path(args.agent_output)
    extract_output_path = Path(args.extract_output)

    if args.skip_agent:
        agent_payload = _load_json(agent_output_path)
    else:
        agent_payload = run_agent(args.master_query, agent_output_path)

    links = parse_agent_links(agent_payload)

    if args.limit is not None:
        links = links[:args.limit]

    return await run_extraction(
        links,
        output_path=extract_output_path,
        provider=args.provider,
        input_format=args.input_format,
        chunk_token_threshold=args.chunk_token_threshold,
        overlap_rate=args.overlap_rate,
        apply_chunking=not args.no_chunking,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Integrate ReAct discovery with Crawl4AI extraction."
    )
    parser.add_argument(
        "--master-query",
        default=None,
        help="Optional custom master query for the ReAct discovery node.",
    )
    parser.add_argument(
        "--skip-agent",
        action="store_true",
        help="Use the existing agent JSON file instead of running live discovery.",
    )
    parser.add_argument(
        "--agent-output",
        default=str(AGENT_OUTPUT_FILE),
        help="Where the ReAct discovery JSON is read from or written to.",
    )
    parser.add_argument(
        "--extract-output",
        default=str(EXTRACT_OUTPUT_FILE),
        help="Where the combined extraction JSON should be saved.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of discovered links to extract.",
    )
    parser.add_argument(
        "--provider",
        default="litellm_proxy/lite",
        help='LiteLLM provider string, e.g. "litellm_proxy/lite".',
    )
    parser.add_argument(
        "--input-format",
        default="markdown",
        choices=["markdown", "html", "fit_markdown"],
        help="Which crawled content form is passed to the LLM.",
    )
    parser.add_argument("--chunk-token-threshold", type=int, default=1200)
    parser.add_argument("--overlap-rate", type=float, default=0.1)
    parser.add_argument("--no-chunking", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=1500)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = asyncio.run(run_pipeline(args))
    print(f"Extraction complete: saved {len(output['items'])} item(s) to {Path(args.extract_output)}")


if __name__ == "__main__":
    main()
