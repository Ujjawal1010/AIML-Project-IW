# Extraction Node

This folder contains the Crawl4AI extraction step used by the Impact Weaver
pipeline.

## Files

| File | Purpose |
|---|---|
| `extraction_node.py` | Extracts one structured JSON object per discovered URL. Grant URLs use `GrantItem`; news URLs use `NewsItem`. |
| `extracted_items.json` | Default saved output from the extraction node. |

## Output Shape

The extractor saves a single JSON object:

```json
{
  "items": []
}
```

Each discovered URL contributes exactly one object to `items`.

For `grant` URLs, the object follows `GrantItem`.

For `news` URLs, the object follows `NewsItem`:

- `title`: article headline/title
- `summary`: all important points as one paragraph
- `published_date`: article publication date, if available
- `publisher`: publisher, department, or author
- `url`: original news URL

## Usage

The usual entrypoint is the root pipeline:

```bash
python pipeline.py
```

To run only reranking with a saved extraction output:

```bash
python pipeline.py --skip-extract
```
