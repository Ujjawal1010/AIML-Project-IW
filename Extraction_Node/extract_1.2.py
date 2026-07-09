
"""
extract.py
==========
Extract structured JSON data from a webpage using Crawl4AI's LLM-based
extraction strategy (`LLMExtractionStrategy`).

This file follows ONLY what is documented at:
    https://docs.crawl4ai.com/extraction/llm-strategies/

No extra Crawl4AI features (deep crawling, CSS extraction, hooks, etc.)
are used — just the plain LLM extraction flow described in the docs:

    1. Define a Pydantic model  -> becomes the JSON `schema`
    2. Build an `LLMExtractionStrategy` with that schema
    3. Put the strategy inside a `CrawlerRunConfig`
    4. Run `AsyncWebCrawler.arun(url, config=...)`
    5. Read `result.extracted_content` (a JSON string) and `json.loads()` it
    6. Optionally print token usage with `llm_strategy.show_usage()`

Before running:
    pip install -U crawl4ai
    crawl4ai-setup                     # installs/configures the headless browser
    export OPENAI_API_KEY="sk-..."     # or whichever provider you use

Usage:
    python extract.py "https://example.com/products" \
        --instruction "Extract all product names and prices" \
        --provider "openai/gpt-4o-mini"
"""

import os
import json
import asyncio
import argparse
from typing import List, Optional, Union, Literal, Annotated

from pydantic import BaseModel, Field

from crawl4ai import (
    AsyncWebCrawler,
    BrowserConfig,
    CrawlerRunConfig,
    CacheMode,
    LLMConfig,
)
from crawl4ai import LLMExtractionStrategy


# ---------------------------------------------------------------------------
# 1. DEFINE THE OUTPUT SCHEMA
# ---------------------------------------------------------------------------
# Crawl4AI's LLMExtractionStrategy can extract data conforming to a JSON
# schema. The docs recommend building that schema from a Pydantic model via
# `YourModel.model_json_schema()`.
#
# Grants and news items don't actually share one shape — a grant needs
# funding-specific fields (amount, eligibility, application deadline/URL)
# that make no sense on a news item, and a news item needs fields (source,
# published date) that make no sense on a grant. Rather than one flat model
# with a pile of "fill this in only if it applies" optional fields, this
# defines two separate Pydantic models — `GrantItem` and `NewsItem` — and
# combines them into a *discriminated union* keyed on `category`. Pydantic
# (v2) turns that into a JSON schema with a `oneOf` + `discriminator`, so the
# schema itself documents which fields belong to which category instead of
# relying on the LLM to guess which optional fields are relevant.
#
# NOTE: this is still the exact same documented mechanism — a Pydantic
# model's `model_json_schema()` passed into `LLMExtractionStrategy` — just a
# richer model. If your chosen LLM provider struggles with `oneOf`/
# `discriminator` schemas (some smaller/local models handle nested schemas
# less reliably), a simple fallback is to run `extract_from_url()` twice:
# once with a `GrantItem`-only schema/instruction, once with a
# `NewsItem`-only schema/instruction, then merge the two result lists.
# ---------------------------------------------------------------------------
class GrantItem(BaseModel):
    """Schema used when an extracted item is a grant / funding scheme."""
    category: Literal["grant"] = Field(
        "grant", description="Fixed discriminator value for grant items"
    )
    title: str = Field(..., description="The name of the grant or funding scheme")
    description: str = Field(
        None, description="A short summary of what the grant funds or its purpose"
    )
    funding_amount: Optional[str] = Field(
        None,
        description="The grant amount, funding size, or value range, if stated",
    )
    eligibility: Optional[str] = Field(
        None, description="Who is eligible to apply for this grant, if stated"
    )
    start_date: str = Field(
        None, description="The date applications open, if present"
    )
    end_date: Optional[str] = Field(
        None,
        description="The application deadline / closing date for the grant, if present",
    )
    application_mode: Optional[str] = Field(
        None,
        description="Mode of application, such as online, offline, email, postal, or not specified",
    )
    application_url: Optional[str] = Field(
        None,
        description="The URL for applying, but only if the application mode is online and a link is present",
    )


class NewsItem(BaseModel):
    """Schema used when an extracted item is a news item / announcement."""
    category: Literal["news"] = Field(
        "news", description="Fixed discriminator value for news items"
    )
    title: str = Field(..., description="The headline of the news item")
    summary: str = Field(
        None, description="A short summary of the news content"
    )
    published_date: str = Field(
        None, description="The date the news item was published or posted, if present"
    )
    source: str = Field(
        None,
        description="The publisher, department, or author of the news item, if stated",
    )
    url: str = Field(
        None, description="A link to the full news article, if present"
    )


# The discriminated union: Pydantic selects GrantItem vs. NewsItem based on
# the value of the `category` field, and the generated schema documents both
# shapes so the LLM knows exactly which fields go with which category.
ExtractedItem = Annotated[Union[GrantItem, NewsItem], Field(discriminator="category")]


class ExtractionResult(BaseModel):
    """Top-level container: the list of items the LLM extracts from the page."""
    items: List[ExtractedItem] = Field(
        default_factory=list,
        description="All items extracted from the page content, each either a grant or a news item",
    )


# ---------------------------------------------------------------------------
# 2. CORE EXTRACTION FUNCTION
# ---------------------------------------------------------------------------
async def extract_from_url(
        url: str,
        instruction: str = "Extract all important news from this article, only from the main content and not from the related post or post that appear of the side of the webpage." ,
        provider: str = "groq/llama-3.3-70b-versatile",
        input_format: str = "markdown",  # the input file type being passed to LLM
        chunk_token_threshold: int = 800,
        overlap_rate: float = 0.1,  # 10% overlap so info isn't lost between chunks
        apply_chunking: bool = True,
        temperature: float = 0.0,  # controls creativity of LLM
        max_tokens: int = 1500,  # maximum number of tokens LLM can return in answer
        headless: bool = True,  # causes the browser to run invisibly in bg
) -> dict:
    """
    Crawl `url` and extract structured JSON data from it using an LLM.

    Parameters mirror the ones documented under "4. Key Parameters" in the
    Crawl4AI LLM Strategies docs.

    Returns
    -------
    dict with keys:
        "success": bool
        "data": parsed JSON (list/dict) if success else None
        "error": error message if not success
        "usage": token usage info (may be partial depending on provider)
    """

    # -- 2a. Configure the LLM provider (provider-agnostic via LiteLLM) -----
    # Format is "<provider>/<model_name>", e.g. "openai/gpt-4o-mini",
    # "ollama/llama2", "anthropic/claude-3-5-sonnet-latest", etc.
    llm_config = LLMConfig(
        provider= provider,
        api_token=os.getenv("GROQ_API_KEY"),  # swap env var if using another provider
    )

    # -- 2b. Build the LLM extraction strategy -------------------------------
    llm_strategy = LLMExtractionStrategy(
        llm_config=llm_config,
        schema=ExtractionResult.model_json_schema(),  # JSON schema from Pydantic model
        extraction_type="schema",  # "schema" -> strict JSON conforming to schema
        instruction=instruction,  # what to extract, in plain English
        chunk_token_threshold=chunk_token_threshold,  # max tokens per chunk sent to the LLM
        overlap_rate=overlap_rate,  # overlap between chunks to preserve context
        apply_chunking=apply_chunking,  # auto-split long pages into chunks
        input_format=input_format,  # "markdown" | "html" | "fit_markdown"
        extra_args={"temperature": temperature, "max_tokens": max_tokens},
        verbose=True,
    )

    # -- 2c. Strategy goes inside CrawlerRunConfig, NOT directly in arun() --
    crawl_config = CrawlerRunConfig(
        extraction_strategy=llm_strategy,
        cache_mode=CacheMode.BYPASS,  # always fetch fresh content, don't use cache
    )

    # -- 2d. Browser configuration (headless crawler) ------------------------
    browser_cfg = BrowserConfig(headless=headless)

    # -- 2e. Run the crawl + extraction --------------------------------------
    async with AsyncWebCrawler(config=browser_cfg) as crawler:
        result = await crawler.arun(url=url, config=crawl_config)

        # Always show token usage so you can monitor cost/consumption.
        llm_strategy.show_usage()

        if not result.success:
            return {
                "success": False,
                "data": None,
                "error": result.error_message,
                "usage": getattr(llm_strategy, "total_usage", None),
            }

        # `result.extracted_content` is a JSON string produced by the LLM.
        # Parse it defensively: schema extraction is best-effort — the model
        # can occasionally return invalid or partial JSON (see docs, section
        # "10. Best Practices & Caveats").
        try:
            data = json.loads(result.extracted_content)
        except json.JSONDecodeError as e:
            return {
                "success": False,
                "data": None,
                "error": f"Failed to parse LLM output as JSON: {e}",
                "usage": getattr(llm_strategy, "total_usage", None),
            }

        return {
            "success": True,
            "data": data,
            "error": None,
            "usage": getattr(llm_strategy, "total_usage", None),
        }


# ---------------------------------------------------------------------------
# 3. COMMAND-LINE ENTRY POINT
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract structured JSON from a URL using Crawl4AI's LLMExtractionStrategy."
    )
    parser.add_argument("url", help="The URL to crawl and extract data from")
    parser.add_argument(
        "--instruction",
        default=(
            "Extract all relevant items from the page content as structured JSON. "
            "For each item, first decide whether it is a 'grant' (a funding "
            "scheme, scholarship, or application opportunity) or a 'news' item "
            "(an announcement, update, or press release). Then fill in only "
            "the fields that apply to that category."
        ),
        help="Natural-language instruction telling the LLM what to extract",
    )
    parser.add_argument(
        "--provider",
        default="groq/llama-3.3-70b-versatile",
        help='LLM provider string, e.g. "groq/llama-3.3-70b-versatile"',
    )
    parser.add_argument(
        "--input-format",
        default="markdown",
        choices=["markdown", "html", "fit_markdown"],
        help="Which crawled content form is passed to the LLM",
    )
    parser.add_argument("--chunk-token-threshold", type=int, default=1200)
    parser.add_argument("--overlap-rate", type=float, default=0.1)
    parser.add_argument("--no-chunking", action="store_true", help="Disable automatic chunking")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=1500)
    parser.add_argument("--output", default="extracted_output.json", help="Where to save the JSON result")
    return parser.parse_args()


async def main():
    args = parse_args()

    result = await extract_from_url(
        url=args.url,
        instruction=args.instruction,
        provider=args.provider,
        input_format=args.input_format,
        chunk_token_threshold=args.chunk_token_threshold,
        overlap_rate=args.overlap_rate,
        apply_chunking=not args.no_chunking,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
    )

    if result["success"]:
        print("\n--- EXTRACTED DATA ---")
        print(json.dumps(result["data"], indent=2, ensure_ascii=False))

        # Persist the structured JSON output to disk.
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(result["data"], f, indent=2, ensure_ascii=False)
        print(f"\nSaved structured JSON to: {args.output}")
    else:
        print("\n--- EXTRACTION FAILED ---")
        print("Error:", result["error"])


if __name__ == "__main__":
    asyncio.run(main())