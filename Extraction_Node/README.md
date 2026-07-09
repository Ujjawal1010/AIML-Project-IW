# Crawl4AI LLM Extraction — Structured JSON from Any URL

This project implements the **LLM-based extraction strategy** exactly as documented at:
https://docs.crawl4ai.com/extraction/llm-strategies/

It uses **only** the features described on that page:
`LLMExtractionStrategy`, `LLMConfig`, `CrawlerRunConfig`, `BrowserConfig`,
`AsyncWebCrawler`, and Pydantic schemas — nothing else (no CSS/XPath
extraction, no deep crawling, no hooks).

## Files

| File | Purpose |
|---|---|
| `extract.py` | General-purpose CLI script: give it a URL + instruction, get back structured JSON, using a generic `title/description/value` schema. |
| `extract_knowledge_graph.py` | The docs' own "Knowledge Graph" example (entities + relationships), showing nested schemas. |
| `requirements.txt` | Python dependencies. |

## How it works (per the docs)

1. **Define a schema** — a Pydantic `BaseModel` describing the JSON shape you want. Converted via `YourModel.model_json_schema()`.
2. **Configure the LLM** — `LLMConfig(provider="openai/gpt-4o-mini", api_token=...)`. Any [LiteLLM](https://github.com/BerriAI/litellm)-supported provider works (OpenAI, Ollama, Anthropic, etc.) by changing the `provider` string.
3. **Build `LLMExtractionStrategy`** with:
   - `schema` — the JSON schema from step 1
   - `extraction_type="schema"` — strict, schema-conforming output
   - `instruction` — plain-English description of what to extract
   - `chunk_token_threshold`, `overlap_rate`, `apply_chunking` — control how large pages are split into chunks before being sent to the LLM
   - `input_format` — `"markdown"` (default), `"html"`, or `"fit_markdown"`
   - `extra_args` — LLM parameters like `temperature`, `max_tokens`
4. **Put the strategy inside `CrawlerRunConfig(extraction_strategy=...)`** — strategies always go in the run config, not in `arun()` directly.
5. **Run the crawl** with `AsyncWebCrawler(...).arun(url=..., config=crawl_config)`.
6. **Read the result**: `result.extracted_content` is a JSON string. Parse it with `json.loads(...)`.
7. **Check token usage** with `llm_strategy.show_usage()`.

## Setup

```bash
pip install -r requirements.txt
crawl4ai-setup          # installs/configures the headless browser used by Crawl4AI

# Set your LLM provider's API key. For the default provider (OpenAI):
export OPENAI_API_KEY="sk-..."
```

## Usage

### Generic extraction

```bash
python extract.py "https://example.com/products" \
    --instruction "Extract all product names and prices" \
    --provider "openai/gpt-4o-mini" \
    --input-format markdown
```

This prints the structured JSON to the console and saves it to
`extracted_output.json`.

Useful flags:
- `--provider` — e.g. `openai/gpt-4o-mini`, `ollama/llama2`, `anthropic/claude-3-5-sonnet-latest`
- `--input-format` — `markdown` | `html` | `fit_markdown`
- `--chunk-token-threshold` — max tokens per chunk (default `1200`)
- `--overlap-rate` — overlap between chunks, e.g. `0.1` = 10% (default `0.1`)
- `--no-chunking` — disable automatic chunking (single-pass extraction)
- `--temperature`, `--max-tokens` — LLM generation parameters
- `--output` — output JSON file path (default `extracted_output.json`)

### Knowledge graph example

```bash
python extract_knowledge_graph.py
```

Extracts entities and relationships from a page (defaults to the docs'
example URL, `https://www.nbcnews.com/business`) and saves the result to
`kb_result.json`.

## Notes / Best Practices (from the docs)

- LLM extraction is **slower and costlier** than schema-based CSS/XPath
  extraction. If the page structure is consistent, prefer
  `JsonCssExtractionStrategy` instead.
- `extraction_type="schema"` output is best-effort — the model can
  occasionally return invalid or partial JSON. Both scripts handle this
  with try/except around `json.loads(...)`, and the knowledge-graph example
  additionally validates the parsed JSON against the Pydantic model.
- Use `chunk_token_threshold` / `overlap_rate` / `apply_chunking` to handle
  pages that exceed your model's context window.
- Always call `show_usage()` to monitor token consumption and cost.
