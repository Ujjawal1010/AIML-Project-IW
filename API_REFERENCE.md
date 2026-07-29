# Impact Weaver API Reference

This document provides a comprehensive guide to the input parameters and the output JSON structure for the Impact Weaver AI/ML Pipeline API.

---

## 1. Input Parameters

When making a `POST /pipeline/run` or `POST /pipeline/run-background` request, you can supply a JSON body to customize the pipeline's behavior. Below is a detailed explanation of every available parameter.

### Discovery Parameters
* **`master_query`** *(string, optional, default: `null`)*
  A custom search prompt passed to the ReAct discovery node. Use this to override the default search topic when looking for live web links.
* **`limit`** *(integer, optional, default: `null`)*
  Caps the maximum number of discovered URLs to process during the extraction phase. Highly recommended for fast testing runs.

### Extraction Parameters
* **`provider`** *(string, default: `"litellm_proxy/lite"`)*
  Specifies the LLM provider model string used by Crawl4AI to perform structured data extraction.
* **`input_format`** *(enum, default: `"markdown"`)*
  Determines the format of scraped web page content sent to the extraction LLM. Options are `"markdown"`, `"html"`, or `"fit_markdown"`. 
  *Note: The default is `"markdown"` to save LLM tokens. If image extraction fails on certain sites, you can change this to `"html"` for 100% extraction accuracy.*
* **`chunk_token_threshold`** *(integer, default: `1200`)*
  The maximum token length per chunk when Crawl4AI splits long web pages into smaller pieces for LLM processing.
* **`overlap_rate`** *(float, default: `0.1`)*
  The fraction (e.g., `0.1` = 10%) of token overlap between adjacent chunks to prevent context loss at chunk boundaries.
* **`no_chunking`** *(boolean, default: `false`)*
  When `true`, forces Crawl4AI to send the entire web page to the LLM as a single prompt without breaking it into chunks.
* **`temperature`** *(float, default: `0.0`)*
  Controls LLM creativity. Set to `0.0` for deterministic, factual, and strictly accurate data extraction.
* **`max_tokens`** *(integer, default: `1500`)*
  The maximum number of output tokens the LLM can generate in its JSON response per extraction call.

### Reranking Parameters
* **`query`** *(string, optional, default: pipeline default)*
  A custom relevance query passed to the reranking node to score extracted items against specific topics.
* **`top_fraction`** *(float, default: `0.10`)*
  The percentage of total items (e.g., `0.10` = top 10%) kept during reranking after scoring.
* **`top_k`** *(integer, optional, default: `null`)*
  Specifies a fixed number of top-ranked items to retain, overriding `top_fraction` if set.
* **`per_category_top`** *(boolean, default: `false`)*
  When `true`, applies the top cutoff separately to grants and news items to guarantee representation for both categories.
* **`fusion_method`** *(enum, default: `"weighted_sum"`)*
  Algorithm used to combine lexical, semantic, recency, and rule scores during reranking. Options are `"weighted_sum"` or Reciprocal Rank Fusion (`"rrf"`).
* **`no_semantic_rerank`** *(boolean, default: `false`)*
  When `true`, disables sentence-transformer embeddings and relies purely on lexical BM25 and rule-based heuristic scoring.
* **`allow_remote_model_downloads`** *(boolean, default: `false`)*
  Allows downloading sentence-transformer models from HuggingFace at runtime if they are missing from the local cache.

### Debugging & System Parameters
* **`skip_agent`** *(boolean, default: `false`)*
  When `true`, skips live web discovery and uses existing local JSON links from previous runs (useful for local debugging).
* **`skip_extract`** *(boolean, default: `false`)*
  When `true`, skips both discovery and web crawling to re-run only the reranking stage on previously extracted JSON data.
* **`save_to_mongo`** *(boolean, default: `true`)*
  When `true`, automatically saves the selected and unselected pipeline outputs to MongoDB Atlas in the background.
* **`include_not_selected`** *(boolean, default: `false`)*
  When `true`, includes discarded/low-scoring grants and news items in the final API JSON response payload.
* **`include_metadata`** *(boolean, default: `false`)*
  When `true`, wraps the response with execution metadata (e.g., `pipeline_run_id`, `mongo_save` status, and `total_runtime_seconds`).

---

## 2. Output JSON Structure

The API output JSON structure depends on your request settings (`include_metadata` and `include_not_selected`).

### Default Output Structure
By default, the API returns a simple JSON object containing a list of top-selected items:

```json
{
  "items": [
    { ... },
    { ... }
  ]
}
```

### Output Structure with Metadata
If you set `"include_metadata": true`, the response is wrapped with execution details:

```json
{
  "pipeline_run_id": "a1b2c3d4-e5f6-7890-abcd-1234567890ab",
  "total_runtime_seconds": 18.45,
  "mongo_save": "completed",
  "selected": {
    "items": [
      { ... }
    ]
  },
  "not_selected": {               // <-- Included ONLY if include_not_selected: true
    "grant_items": [ ... ],
    "news_items": [ ... ]
  }
}
```

* **`pipeline_run_id`**: Unique UUID generated for this execution run.
* **`total_runtime_seconds`**: Total execution time taken by the pipeline in seconds.
* **`mongo_save`**: Status of MongoDB Atlas persistence (`"completed"`, `"scheduled"`, or error details).
* **`selected`**: Object holding the final curated list of top items.
* **`not_selected`**: Contains lower-scoring items that were processed but didn't make the top cutoff.

---

## 3. Item Schemas

Each object inside the `items` array is either a **Grant** or a **News** item, distinguished by the `"category"` field.

### Grant Item (`"category": "grant"`)
Grants represent funding opportunities, scholarships, or open calls.

```json
{
  "category": "grant",
  "title": "CSR Education & Women Empowerment Grant 2026",
  "description": "Funding for grassroots education projects across rural India.",
  "funding_amount": "₹50,00,000",
  "eligibility": "Registered Indian NGOs with 80G and 12A certifications.",
  "start_date": "2026-06-01",
  "end_date": "2026-08-31",
  "application_mode": "Online portal",
  "application_url": "https://example.org/apply",
  "main_media_url": "https://example.org/banner.jpg",
  "final_score": true,                 
  "rank": null,                         
  "score_breakdown": {
    "bm25": 0.85,
    "bi_encoder": 0.78,
    "cross_encoder": 0.91,
    "recency": 1.0,
    "completeness": 0.9,
    "grant_deadline": 1.0,
    "grant_amount": 0.8,
    "grant_indian_ngo_relevance": 0.95
  }
}
```
* **`final_score`**: A boolean (`true` means the grant is relevant to Indian NGOs and its deadline has not passed).
* **`rank`**: Unused (`null`) because grants are strictly accepted or rejected based on eligibility and deadlines, rather than ranked.

### News Item (`"category": "news"`)
News items represent sector updates, announcements, or articles.

```json
{
  "category": "news",
  "title": "New Government CSR Guidelines Announced for 2026",
  "summary": "The Ministry of Corporate Affairs has updated compliance requirements...",
  "published_date": "July 25, 2026",
  "publisher": "Economic Times",
  "url": "https://economictimes.example.com/news/csr-2026",
  "main_media_url": "https://economictimes.example.com/media/news_photo.png",
  "final_score": 0.892,                
  "rank": 1,                           
  "score_breakdown": {
    "bm25": 0.82,
    "bi_encoder": 0.88,
    "cross_encoder": 0.90,
    "recency": 0.95,
    "completeness": 0.85,
    "source_credibility": 0.90,
    "news_indian_ngo_relevance": 0.92
  }
}
```
* **`final_score`**: A numeric relevance score (float between 0.0 and 1.0).
* **`rank`**: The 1-indexed position of the item after reranking (1 = highest rank).

### The `score_breakdown` Object
Both item types include a `score_breakdown` dictionary. This provides transparency by detailing every individual signal that contributed to the final evaluation:
* **Lexical & Semantic Match:** `bm25`, `bi_encoder`, `cross_encoder`
* **Quality Signals:** `recency`, `completeness`
* **Grant-Specific:** `grant_deadline`, `grant_amount`, `grant_indian_ngo_relevance`
* **News-Specific:** `source_credibility`, `news_indian_ngo_relevance`
