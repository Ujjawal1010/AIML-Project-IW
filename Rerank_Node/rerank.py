"""
rerank.py
=========
A hybrid reranking node for the flat item list produced by extract.py's
`LLMExtractionStrategy` pipeline (see ExtractionResult / ExtractedItem there).

This is meant to be dropped in immediately AFTER extract.py in a pipeline:

    extract.py  --url-->  ExtractionResult (JSON)  --query-->  rerank.py  -->  RerankedResult (JSON)

WHY EACH SIGNAL IS INCLUDED
----------------------------------------------------------------------------
Retrieval systems generally get better results from *combining* several
independent judges of "relevance" than from trusting a single one, because
each signal fails in different, mostly-uncorrelated ways. This node fuses:

  1. BM25 (lexical)         - cheap, exact-keyword aware, good for scheme
                              names / acronyms / dates a dense model may
                              blur together. Weak on paraphrase/synonymy.
  2. Bi-encoder (dense)     - encodes the query and each item independently
                              into one embedding, compares via cosine sim.
                              Fast (O(n) encodes, no cross-attention),
                              captures semantic/paraphrase relevance that
                              BM25 misses. Weaker on fine-grained relevance
                              because query and doc never actually attend
                              to each other.
  3. Cross-encoder          - encodes (query, item) jointly through one
                              transformer so every query token can attend
                              to every doc token. Materially more accurate
                              than a bi-encoder, but O(n) *joint* forward
                              passes -> too slow to run over a huge corpus,
                              but perfectly fine over the modest candidate
                              set a single page-extraction produces (this is
                              the standard "retrieve cheap, rerank precise"
                              cascade used in most production search stacks).
  4. Recency                - freshness of the item (see note on
                              `start_date` below). A perfectly on-topic but
                              stale news item is usually less useful than a
                              recent one.
  5. Completeness           - fraction of optional fields the extractor
                              actually filled in. This is a *data quality*
                              proxy, not a relevance signal: a sparsely
                              filled item is more likely a mis-extraction /
                              stub than a genuinely thin listing, so it gets
                              a small penalty rather than competing on equal
                              footing with well-formed items.
  6. [grants only] Deadline - how actionable the grant's application window
                              still is (see `_grant_deadline_score`).
  7. [grants only] Amount   - the size of the grant/funding on offer,
                              log-scaled and corpus-relative (see
                              `_grant_amount_scores`).

All seven are normalised to [0, 1] and combined via a configurable fusion
strategy (weighted sum, or Reciprocal Rank Fusion) - see `RerankConfig`.

A NOTE ON "PUBLISH DATE"
----------------------------------------------------------------------------
ExtractedItem (extract.py) has no dedicated `publish_date` field. Its
`start_date` field's own docstring says it covers "the start date of the
grant, news item, event, or application window" - i.e. for a `news item`
row this *is* the publish date, and for a `grant`/`event` row it's the
opening date. We therefore use `start_date` as the recency signal for all
categories. This is documented here rather than silently assumed, since it
is a deliberate mapping decision, not a fact stated in the source schema.

REQUIREMENTS
----------------------------------------------------------------------------
    pip install rank_bm25 sentence-transformers python-dateutil pydantic

Each dependency is imported lazily / defensively so that importing this
module for its Pydantic schemas alone never requires a GPU or a multi-GB
`sentence-transformers` install.

USAGE
----------------------------------------------------------------------------
    # As a library:
    from rerank import RerankerNode, RerankConfig
    node = RerankerNode(RerankConfig(top_fraction=0.10))
    result = node.rerank(extraction_result_dict, query="renewable energy grants for startups")

    # As a pipeline "node" (e.g. inside a LangGraph-style state dict):
    from rerank import rerank_node
    state = rerank_node(state, query=state["query"])

    # From the command line:
    python rerank.py extracted_output.json --query "renewable energy grants" --top-fraction 0.1
    python rerank.py --demo   # smoke-test on a small built-in synthetic dataset
"""

from __future__ import annotations

import argparse
import json
import math
import re
from datetime import datetime, timezone
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# 0. OPTIONAL / HEAVY DEPENDENCIES — imported defensively.
#    rank_bm25             -> lexical BM25 scoring
#    python-dateutil        -> flexible date parsing
#    sentence-transformers  -> bi-encoder + cross-encoder (imported lazily,
#                              inside RerankerNode, since it drags in torch)
# ---------------------------------------------------------------------------
try:
    from rank_bm25 import BM25Okapi
    _HAS_BM25 = True
except ImportError:
    _HAS_BM25 = False

try:
    from dateutil import parser as _dateutil_parser
    _HAS_DATEUTIL = True
except ImportError:
    _HAS_DATEUTIL = False


# ---------------------------------------------------------------------------
# 1. INPUT SCHEMA — mirrors extract.py's ExtractedItem / ExtractionResult.
#    Kept as a literal copy (rather than an import) so this file can be
#    dropped anywhere and run standalone. If both files live in the same
#    project/package, prefer `from extract import ExtractedItem,
#    ExtractionResult` instead, so the two schemas can never drift apart.
# ---------------------------------------------------------------------------
class ExtractedItem(BaseModel):
    """A single structured record, identical in shape to extract.py's model."""
    title: str = Field(..., description="The name/title of the extracted item")
    description: Optional[str] = Field(None, description="A short description or summary of the item, if present")
    category: Optional[str] = Field(None, description="Whether the item is a grant, news item, event, scheme, or other type")
    start_date: Optional[str] = Field(None, description="The start date of the grant, news item, event, or application window, if present")
    end_date: Optional[str] = Field(None, description="The end date, deadline, closing date, or application due date, if present")
    application_mode: Optional[str] = Field(None, description="Mode of application, such as online, offline, email, postal, or not specified")
    application_url: Optional[str] = Field(None, description="The URL for applying, but only if the application mode is online and a link is present")
    value: Optional[str] = Field(None, description="A key value associated with the item, such as grant amount, funding size, date, or number, if present")


class ExtractionResult(BaseModel):
    """Top-level container matching extract.py's output: `{"items": [...]}`."""
    items: List[ExtractedItem] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# 2. OUTPUT SCHEMA — identical to the input schema, plus rank + scores.
# ---------------------------------------------------------------------------
class ScoreBreakdown(BaseModel):
    """Every individual signal that fed into an item's final_score, kept on
    the item itself so the ranking is auditable/debuggable rather than a
    black box."""
    bm25: float
    bi_encoder: float
    cross_encoder: float
    recency: float
    completeness: float
    grant_deadline: Optional[float] = None   # populated only for category == "grant"
    grant_amount: Optional[float] = None     # populated only for category == "grant"


class RerankedItem(ExtractedItem):
    """Same fields as ExtractedItem, plus the reranker's verdict."""
    rank: int = Field(..., description="1-indexed rank after reranking (1 = most relevant)")
    final_score: float = Field(..., description="Final fused relevance score in [0, 1] used to produce `rank`")
    score_breakdown: ScoreBreakdown = Field(..., description="The individual component scores behind final_score")


class RerankedResult(BaseModel):
    """Top-level output container."""
    query: str
    items: List[RerankedItem]
    total_candidates: int
    returned_count: int
    top_fraction: float
    fusion_method: str
    weights: Dict[str, float]


# ---------------------------------------------------------------------------
# 3. HYPERPARAMETERS — every tunable knob lives here, nowhere else.
# ---------------------------------------------------------------------------
class RerankConfig(BaseModel):
    # --- how many results to keep (the "tunable hyperparameter" the task asked for) ---
    top_fraction: float = Field(0.10, description="Fraction of candidates to keep, e.g. 0.10 = top 10%")
    top_k: Optional[int] = Field(None, description="If set, keep exactly this many items instead of a fraction")
    min_items_returned: int = Field(1, description="Never return fewer than this many items, even for tiny candidate sets")

    # --- fusion strategy ---
    fusion_method: Literal["weighted_sum", "rrf"] = Field(
        "weighted_sum",
        description=(
            "'weighted_sum' gives you direct, interpretable control per signal "
            "(good default here since grant deadline/amount need their own explicit weight). "
            "'rrf' (Reciprocal Rank Fusion) is scale-free and more robust when component "
            "score distributions are wildly different, at the cost of losing magnitude info."
        ),
    )
    rrf_k: int = Field(60, description="RRF smoothing constant; 60 is the standard value from the original RRF paper's recommendation range")

    weights: Dict[str, float] = Field(
        default_factory=lambda: {
            "bm25": 0.14,
            "bi_encoder": 0.14,
            "cross_encoder": 0.14,
            "recency": 0.14,
            "completeness": 0.14,
            "grant_deadline": 0.14,
            "grant_amount": 0.14,
        },
        description="Relative weight of each signal. Grant-only weights are ignored for non-grant items "
                    "(and the remaining weights are renormalised so missing signals don't unfairly punish an item).",
    )

    # --- models ---
    bi_encoder_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    cross_encoder_model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    device: str = "cpu"

    # --- cascade optimisation ---
    cross_encoder_prefilter_fraction: float = Field(
        1.0,
        description=(
            "Only run the (expensive) cross-encoder on the top X fraction of items ranked by "
            "the cheap BM25+bi-encoder combo; the rest get a cross-encoder score of 0. "
            "1.0 (default) scores every candidate — safe/simple. Lower this (e.g. 0.3) if your "
            "candidate sets get into the hundreds/thousands and cross-encoder latency matters."
        ),
    )

    # --- recency ---
    recency_half_life_days: float = Field(30.0, description="Days for the recency score to decay to 0.5; tune per domain (e.g. 7 for breaking news, 90 for slow-moving schemes)")
    recency_default_score: float = Field(0.5, description="Neutral score used when no publish date could be parsed, so missing data isn't punished")

    # --- grants ---
    exclude_expired_grants: bool = Field(True, description="Drop grants whose end_date has already passed before scoring/ranking at all")
    grant_min_days_needed: float = Field(3.0, description="Below this many days-remaining, a deadline is treated as unactionable (score 0)")
    grant_ideal_days_remaining: float = Field(21.0, description="Days-remaining that scores highest — enough runway to prepare a strong application")
    grant_days_std: float = Field(20.0, description="Spread of the deadline 'sweet spot' bump around grant_ideal_days_remaining")
    higher_grant_amount_is_better: bool = Field(True, description="If True, larger grants rank higher; flip to False if you'd rather surface smaller/easier-to-win grants first")


# ---------------------------------------------------------------------------
# 4. PARSING HELPERS
# ---------------------------------------------------------------------------
def _parse_date(raw: Optional[str]) -> Optional[datetime]:
    """Best-effort parse of a free-form date string into a tz-aware datetime.
    Returns None (rather than raising) for empty/placeholder/unparseable
    values, so callers can fall back to a neutral score."""
    if not raw or not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text or text.lower() in {"n/a", "na", "none", "not specified", "unknown", "-"}:
        return None
    if _HAS_DATEUTIL:
        try:
            dt = _dateutil_parser.parse(text, fuzzy=True)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt
        except (ValueError, OverflowError, TypeError):
            return None
    # Minimal fallback if python-dateutil isn't installed.
    for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y", "%m/%d/%Y", "%B %d, %Y", "%d %B %Y", "%b %d, %Y"):
        try:
            return datetime.strptime(text, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return None


_AMOUNT_MULTIPLIERS = {
    "k": 1e3, "thousand": 1e3,
    "lakh": 1e5, "lac": 1e5,
    "crore": 1e7, "cr": 1e7,
    "m": 1e6, "million": 1e6, "mn": 1e6,
    "b": 1e9, "billion": 1e9, "bn": 1e9,
}
# Alternatives are ordered longest/most-specific first so e.g. "million"
# matches before the bare "m" fallback gets a chance to.
_AMOUNT_RE = re.compile(
    r"(?P<num>\d+(?:\.\d+)?)\s*(?P<mult>lakh|lac|crore|cr|thousand|million|mn|billion|bn|k|m|b)?\b",
    re.IGNORECASE,
)
_CURRENCY_HINT_RE = re.compile(r"[$₹]|\brs\.?\b|\binr\b|\busd\b|,", re.IGNORECASE)
_BARE_YEAR_RE = re.compile(r"(19|20)\d{2}")


def _parse_amount(raw: Optional[str]) -> Optional[float]:
    """
    Best-effort extraction of a numeric magnitude from a free-form `value`
    string, e.g. "$50,000", "Rs. 5 Lakh", "up to ₹2 Crore", "USD 1.2 million".

    Returns None when no plausible amount is found — including a guard
    against mistaking a bare year (e.g. a `value` field the extractor
    mistakenly filled with a date — the schema explicitly allows `value` to
    hold "a grant amount, funding size, date, or number") for a monetary
    figure, unless there's an actual currency/multiplier/comma cue.
    This is a heuristic, not a full NLU numeric normaliser — good enough
    for relative within-batch ranking, not for financial reporting.
    """
    if not raw or not isinstance(raw, str):
        return None
    stripped = raw.replace(",", "")
    match = _AMOUNT_RE.search(stripped)
    if not match or not match.group("num"):
        return None

    num_str = match.group("num")
    mult_key = (match.group("mult") or "").lower().rstrip(".")
    has_currency_hint = bool(_CURRENCY_HINT_RE.search(raw))

    if not mult_key and not has_currency_hint and _BARE_YEAR_RE.fullmatch(num_str):
        return None  # looks like a lone year, not an amount

    try:
        num = float(num_str)
    except ValueError:
        return None

    multiplier = _AMOUNT_MULTIPLIERS.get(mult_key, 1.0)
    return num * multiplier


# ---------------------------------------------------------------------------
# 5. NORMALISATION / SCORING HELPERS
# ---------------------------------------------------------------------------
def _minmax_normalize(values: List[Optional[float]], default: float = 0.5) -> List[float]:
    """
    Scale raw scores to [0, 1] via min-max normalisation, corpus-relative
    (meaningful for ranking *within this batch*, not as an absolute score).

    `None` entries (signal unavailable for that item) receive `default` — a
    neutral midpoint — rather than 0, so a missing signal doesn't
    automatically sink an item; it's simply excluded from discriminating
    that item's score.
    """
    known = [v for v in values if v is not None]
    if not known:
        return [default for _ in values]
    lo, hi = min(known), max(known)
    if math.isclose(hi, lo):
        # Every candidate ties on this signal -> it carries no
        # discriminative information; treat everyone as "average".
        return [default if v is None else 1.0 for v in values]
    return [default if v is None else (v - lo) / (hi - lo) for v in values]


def _recency_score(pub_date: Optional[datetime], now: datetime, half_life_days: float, default: float) -> float:
    """
    Exponential-decay freshness score: 1.0 "published now", 0.5 at exactly
    `half_life_days` old, asymptotically -> 0 for old items.

    Exponential (half-life) decay is used instead of a hard cutoff or linear
    ramp because relevance of news/open schemes fades gradually rather than
    falling off a cliff, and a half-life gives one intuitive tuning knob.
    """
    if pub_date is None:
        return default
    age_days = max((now - pub_date).total_seconds() / 86400.0, 0.0)
    return 0.5 ** (age_days / half_life_days)


def _grant_deadline_score(
    end_date: Optional[datetime],
    now: datetime,
    min_days_needed: float,
    ideal_days_remaining: float,
    days_std: float,
) -> Optional[float]:
    """
    Scores how "actionable" a grant's deadline is, in [0, 1].

    Rationale: a ranked list of grants is only useful if the reader can
    still realistically apply. We favour deadlines that are:
      - not already passed (a second safety net here; the primary filter
        is `RerankConfig.exclude_expired_grants`, applied before scoring)
      - not so close there's no time to prepare a real application
        (`min_days_needed`)
      - centred on a configurable "sweet spot" (`ideal_days_remaining`,
        default ~3 weeks out) — enough runway to prepare without the
        opportunity being so far off it's not yet actionable.

    Modelled as a one-sided Gaussian bump around `ideal_days_remaining`
    (spread `days_std`), gated to 0 below `min_days_needed`. Intentionally a
    simple, fully-tunable heuristic rather than anything learned.
    """
    if end_date is None:
        return None
    days_remaining = (end_date - now).total_seconds() / 86400.0
    if days_remaining < min_days_needed:
        return 0.0
    return math.exp(-((days_remaining - ideal_days_remaining) ** 2) / (2 * days_std ** 2))


def _grant_amount_scores(raw_values: List[Optional[str]], higher_is_better: bool) -> List[Optional[float]]:
    """
    Converts free-form `value` strings into a [0, 1] "grant size" score,
    log10-scaled and min-max normalised *within the current candidate batch*
    (a "large grant" is a corpus-relative notion, not a fixed global scale).

    Log-scaling matters because grant sizes commonly span orders of
    magnitude (e.g. a few thousand for a student stipend vs. several crore
    for an infrastructure grant); without it, a handful of huge grants would
    compress every smaller-but-still-relevant grant's score down near 0.

    Returns None (not 0.0) for entries with no parseable amount, so they can
    be excluded from this signal entirely rather than penalised for it.
    """
    amounts = [_parse_amount(v) for v in raw_values]
    log_amounts = [math.log10(a + 1.0) if (a is not None and a > 0) else None for a in amounts]
    normalized = _minmax_normalize(log_amounts, default=0.5)
    scores: List[Optional[float]] = []
    for original, norm in zip(log_amounts, normalized):
        if original is None:
            scores.append(None)
        else:
            scores.append(norm if higher_is_better else 1.0 - norm)
    return scores


def _ranks_desc(values: List[float]) -> List[int]:
    """1-indexed rank of each value within `values`, highest value = rank 1. Used by RRF fusion."""
    order = sorted(range(len(values)), key=lambda i: values[i], reverse=True)
    ranks = [0] * len(values)
    for position, idx in enumerate(order):
        ranks[idx] = position + 1
    return ranks


# ---------------------------------------------------------------------------
# 6. THE RERANKER NODE
# ---------------------------------------------------------------------------
class RerankerNode:
    """
    Reranks the item list from extract.py's ExtractionResult against a
    query, using the hybrid signal set described in the module docstring.

    Usage:
        node = RerankerNode(RerankConfig(top_fraction=0.1))
        result = node.rerank(extraction_result, query="renewable energy grants")
    """

    def __init__(self, config: Optional[RerankConfig] = None):
        self.config = config or RerankConfig()
        self._bi_encoder = None     # lazy-loaded sentence_transformers.SentenceTransformer
        self._cross_encoder = None  # lazy-loaded sentence_transformers.CrossEncoder

    # -- lazy model loading, so `import rerank` alone never needs torch ------
    def _get_bi_encoder(self):
        if self._bi_encoder is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as e:
                raise ImportError(
                    "sentence-transformers is required for bi-encoder scoring. "
                    "Install with: pip install sentence-transformers"
                ) from e
            self._bi_encoder = SentenceTransformer(self.config.bi_encoder_model_name, device=self.config.device)
        return self._bi_encoder

    def _get_cross_encoder(self):
        if self._cross_encoder is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as e:
                raise ImportError(
                    "sentence-transformers is required for cross-encoder scoring. "
                    "Install with: pip install sentence-transformers"
                ) from e
            self._cross_encoder = CrossEncoder(self.config.cross_encoder_model_name, device=self.config.device)
        return self._cross_encoder

    @staticmethod
    def _item_text(item: ExtractedItem) -> str:
        """Text used for BM25/bi-encoder/cross-encoder scoring: title carries
        the most signal, description adds context."""
        parts = [item.title or "", item.description or ""]
        return " ".join(p for p in parts if p).strip()

    # -- individual scorers ---------------------------------------------------
    def _bm25_scores(self, texts: List[str], query: str) -> List[float]:
        if not _HAS_BM25:
            raise ImportError("rank_bm25 is required for BM25 scoring. Install with: pip install rank_bm25")
        tokenized_corpus = [t.lower().split() for t in texts]
        bm25 = BM25Okapi(tokenized_corpus)
        raw_scores = bm25.get_scores(query.lower().split())
        return _minmax_normalize(list(raw_scores))

    def _bi_encoder_scores(self, texts: List[str], query: str) -> List[float]:
        model = self._get_bi_encoder()
        doc_embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        query_embedding = model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
        # Embeddings are L2-normalised, so dot product == cosine similarity.
        # Computed with a plain loop (rather than `@`) so this also works
        # with any encoder that returns plain lists rather than numpy arrays.
        raw = [
            float(sum(a * b for a, b in zip(doc_emb, query_embedding)))
            for doc_emb in doc_embeddings
        ]
        return [(s + 1.0) / 2.0 for s in raw]  # [-1,1] -> [0,1]

    def _cross_encoder_scores(self, texts: List[str], query: str, prefilter_mask: List[bool]) -> List[float]:
        model = self._get_cross_encoder()
        pairs = [(query, t) for t, keep in zip(texts, prefilter_mask) if keep]
        if not pairs:
            return [0.0] * len(texts)
        raw_scores = model.predict(pairs)
        sigmoid_scores = [1.0 / (1.0 + math.exp(-float(s))) for s in raw_scores]
        result: List[float] = []
        idx = 0
        for keep in prefilter_mask:
            if keep:
                result.append(sigmoid_scores[idx])
                idx += 1
            else:
                result.append(0.0)
        return result

    # -- main entry point -----------------------------------------------------
    def rerank(self, extraction_result, query: str) -> RerankedResult:
        if isinstance(extraction_result, dict):
            extraction_result = ExtractionResult(**extraction_result)
        items = list(extraction_result.items)

        if self.config.exclude_expired_grants:
            now_for_filter = datetime.now(timezone.utc)

            def _is_expired_grant(it: ExtractedItem) -> bool:
                if "grant" not in (it.category or "").lower():
                    return False
                d = _parse_date(it.end_date)
                return d is not None and d < now_for_filter

            items = [it for it in items if not _is_expired_grant(it)]

        n = len(items)
        if n == 0:
            return RerankedResult(
                query=query, items=[], total_candidates=0, returned_count=0,
                top_fraction=self.config.top_fraction, fusion_method=self.config.fusion_method,
                weights=self.config.weights,
            )

        now = datetime.now(timezone.utc)
        texts = [self._item_text(it) for it in items]

        # ---- lexical + semantic signals ----
        bm25 = self._bm25_scores(texts, query)
        bi_enc = self._bi_encoder_scores(texts, query)

        # Cascade optimisation: only spend cross-encoder compute on the top
        # fraction by the cheap BM25+bi-encoder combo. Identical to scoring
        # everything when cross_encoder_prefilter_fraction == 1.0 (default).
        combo = [(b + e) / 2.0 for b, e in zip(bm25, bi_enc)]
        prefilter_count = max(1, math.ceil(n * self.config.cross_encoder_prefilter_fraction))
        keep_idx = set(sorted(range(n), key=lambda i: combo[i], reverse=True)[:prefilter_count])
        prefilter_mask = [i in keep_idx for i in range(n)]
        cross_enc = self._cross_encoder_scores(texts, query, prefilter_mask)

        # ---- recency (start_date doubles as publish date; see module docstring) ----
        pub_dates = [_parse_date(it.start_date) for it in items]
        recency = [
            _recency_score(d, now, self.config.recency_half_life_days, self.config.recency_default_score)
            for d in pub_dates
        ]

        # ---- completeness (extraction-quality proxy) ----
        optional_fields = ["description", "start_date", "end_date", "application_mode", "application_url", "value"]
        completeness = [
            sum(1 for f in optional_fields if getattr(it, f, None)) / len(optional_fields)
            for it in items
        ]

        # ---- grant-only signals ----
        is_grant = ["grant" in (it.category or "").lower() for it in items]
        end_dates = [_parse_date(it.end_date) if g else None for it, g in zip(items, is_grant)]
        deadline_scores = [
            _grant_deadline_score(d, now, self.config.grant_min_days_needed,
                                   self.config.grant_ideal_days_remaining, self.config.grant_days_std)
            if g else None
            for d, g in zip(end_dates, is_grant)
        ]
        amount_scores = _grant_amount_scores(
            [it.value if g else None for it, g in zip(items, is_grant)],
            self.config.higher_grant_amount_is_better,
        )

        # ---- fuse ----
        final_scores: List[float]
        breakdowns: List[ScoreBreakdown] = [
            ScoreBreakdown(
                bm25=bm25[i], bi_encoder=bi_enc[i], cross_encoder=cross_enc[i],
                recency=recency[i], completeness=completeness[i],
                grant_deadline=deadline_scores[i], grant_amount=amount_scores[i],
            )
            for i in range(n)
        ]
        w = self.config.weights

        if self.config.fusion_method == "weighted_sum":
            final_scores = []
            for i in range(n):
                components = {
                    "bm25": bm25[i], "bi_encoder": bi_enc[i], "cross_encoder": cross_enc[i],
                    "recency": recency[i], "completeness": completeness[i],
                }
                total_w = sum(w[k] for k in components)
                score = sum(components[k] * w[k] for k in components)

                if is_grant[i]:
                    if deadline_scores[i] is not None:
                        score += deadline_scores[i] * w.get("grant_deadline", 0.0)
                        total_w += w.get("grant_deadline", 0.0)
                    if amount_scores[i] is not None:
                        score += amount_scores[i] * w.get("grant_amount", 0.0)
                        total_w += w.get("grant_amount", 0.0)

                # Renormalise by the weight actually applied, so an item
                # missing a grant sub-signal (e.g. no parseable amount)
                # isn't penalised for an extraction gap rather than its
                # actual relevance.
                final_scores.append(score / total_w if total_w > 0 else 0.0)

        elif self.config.fusion_method == "rrf":
            # Reciprocal Rank Fusion: score = sum(weight / (k + rank)) across
            # each signal's own ranking. Scale-free (only relative order
            # within each signal matters) — a robust choice when component
            # distributions differ wildly (cross-encoder logits vs. BM25
            # vs. a Gaussian deadline bump) and you'd rather not hand-tune
            # relative magnitudes.
            signal_lists = {
                "bm25": bm25, "bi_encoder": bi_enc, "cross_encoder": cross_enc,
                "recency": recency, "completeness": completeness,
            }
            rank_maps = {k: _ranks_desc(v) for k, v in signal_lists.items()}
            k_const = self.config.rrf_k

            grant_idxs = [i for i in range(n) if is_grant[i]]
            deadline_rank, amount_rank = {}, {}
            if grant_idxs:
                d_vals = [deadline_scores[i] if deadline_scores[i] is not None else 0.0 for i in grant_idxs]
                a_vals = [amount_scores[i] if amount_scores[i] is not None else 0.0 for i in grant_idxs]
                d_ranks = _ranks_desc(d_vals)
                a_ranks = _ranks_desc(a_vals)
                deadline_rank = {grant_idxs[j]: d_ranks[j] for j in range(len(grant_idxs))}
                amount_rank = {grant_idxs[j]: a_ranks[j] for j in range(len(grant_idxs))}

            raw_rrf: List[float] = []
            for i in range(n):
                score = sum(w[k] / (k_const + rank_maps[k][i]) for k in signal_lists)
                if is_grant[i] and i in deadline_rank:
                    score += w.get("grant_deadline", 0.0) / (k_const + deadline_rank[i])
                    score += w.get("grant_amount", 0.0) / (k_const + amount_rank[i])
                raw_rrf.append(score)
            # RRF scores aren't naturally in [0,1]; normalise for a
            # consistent output range regardless of fusion_method.
            final_scores = _minmax_normalize(raw_rrf)
        else:
            raise ValueError(f"Unknown fusion_method: {self.config.fusion_method!r}")

        # ---- select the top slice ----
        order = sorted(range(n), key=lambda i: final_scores[i], reverse=True)
        keep_count = self.config.top_k if self.config.top_k is not None else math.ceil(n * self.config.top_fraction)
        keep_count = max(self.config.min_items_returned, min(keep_count, n))
        kept = order[:keep_count]

        reranked_items = [
            RerankedItem(
                **items[i].model_dump(),
                rank=rank + 1,
                final_score=round(final_scores[i], 6),
                score_breakdown=breakdowns[i],
            )
            for rank, i in enumerate(kept)
        ]

        return RerankedResult(
            query=query,
            items=reranked_items,
            total_candidates=n,
            returned_count=len(reranked_items),
            top_fraction=self.config.top_fraction,
            fusion_method=self.config.fusion_method,
            weights=self.config.weights,
        )


# ---------------------------------------------------------------------------
# 7. PIPELINE-NODE ADAPTER
# ---------------------------------------------------------------------------
def rerank_node(state: dict, query: Optional[str] = None, config: Optional[RerankConfig] = None) -> dict:
    """
    Thin adapter so this module can be dropped into a graph/pipeline (e.g. a
    LangGraph-style step) that threads a shared `state` dict between nodes.

    Expects  : state["extracted_data"] == the dict extract.py produced
               (`{"items": [...]}`), and a query via the `query` arg or
               state["query"].
    Returns  : `state` with an added state["reranked_data"] key (the
               RerankedResult as a plain dict).
    """
    q = query or state.get("query")
    if not q:
        raise ValueError("A query is required to rerank against — pass `query=` or set state['query'].")
    node = RerankerNode(config)
    result = node.rerank(state["extracted_data"], q)
    state["reranked_data"] = result.model_dump()
    return state


# ---------------------------------------------------------------------------
# 8. BUILT-IN SYNTHETIC DATASET — for a dependency-light smoke test.
# ---------------------------------------------------------------------------
def _demo_data() -> dict:
    from datetime import timedelta
    today = datetime.now(timezone.utc)
    fmt = lambda dt: dt.strftime("%Y-%m-%d")
    items = [
        {
            "title": "Green Startup Innovation Grant",
            "description": "Funding for early-stage startups building renewable energy hardware or software.",
            "category": "grant",
            "start_date": fmt(today - timedelta(days=10)),
            "end_date": fmt(today + timedelta(days=20)),
            "application_mode": "online",
            "application_url": "https://example.gov/apply/green-startup",
            "value": "up to ₹25 Lakh",
        },
        {
            "title": "Solar Rooftop Subsidy Scheme",
            "description": "Subsidy for households and small businesses installing rooftop solar panels.",
            "category": "grant",
            "start_date": fmt(today - timedelta(days=200)),
            "end_date": fmt(today + timedelta(days=2)),  # very soon — low actionability
            "application_mode": "offline",
            "application_url": None,
            "value": "Rs. 40,000 per kW",
        },
        {
            "title": "National Clean Energy Infrastructure Fund",
            "description": "Large-scale capital grant for clean energy infrastructure projects.",
            "category": "grant",
            "start_date": fmt(today - timedelta(days=5)),
            "end_date": fmt(today - timedelta(days=1)),  # already expired -> filtered out
            "application_mode": "online",
            "application_url": "https://example.gov/apply/clean-energy-fund",
            "value": "₹5 Crore",
        },
        {
            "title": "City Council Approves New Wind Farm",
            "description": "Local news coverage of a new wind energy project approved this week.",
            "category": "news item",
            "start_date": fmt(today - timedelta(days=2)),
            "end_date": None,
            "application_mode": None,
            "application_url": None,
            "value": None,
        },
        {
            "title": "Annual Trade Fair Announced",
            "description": "A general trade fair with no particular renewable-energy focus.",
            "category": "event",
            "start_date": fmt(today - timedelta(days=1)),
            "end_date": fmt(today + timedelta(days=60)),
            "application_mode": "online",
            "application_url": "https://example.com/trade-fair",
            "value": None,
        },
        {
            "title": "Historical Retrospective: Energy Policy in the 1990s",
            "description": "An old archived news piece with no current relevance.",
            "category": "news item",
            "start_date": fmt(today - timedelta(days=900)),
            "end_date": None,
            "application_mode": None,
            "application_url": None,
            "value": None,
        },
    ]
    return {"items": items}


# ---------------------------------------------------------------------------
# 9. COMMAND-LINE ENTRY POINT
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Rerank extract.py's JSON output with a hybrid BM25 + bi-encoder + cross-encoder pipeline."
    )
    p.add_argument("input", nargs="?", default=None, help="Path to the extracted_output.json produced by extract.py")
    p.add_argument("--demo", action="store_true", help="Ignore `input` and rerank a small built-in synthetic dataset instead")
    p.add_argument("--query", default="renewable energy grants and funding opportunities for startups",
                   help="The query/interest to rank items against")
    p.add_argument("--top-fraction", type=float, default=0.10, help="Fraction of items to keep, e.g. 0.10 for top 10%%")
    p.add_argument("--top-k", type=int, default=None, help="Absolute number of items to keep (overrides --top-fraction)")
    p.add_argument("--fusion-method", choices=["weighted_sum", "rrf"], default="weighted_sum")
    p.add_argument("--output", default="reranked_output.json")
    return p.parse_args()


def main():
    args = parse_args()

    if args.demo:
        data = _demo_data()
    else:
        if not args.input:
            raise SystemExit("Provide an input JSON path, or pass --demo to run on a built-in synthetic dataset.")
        with open(args.input, "r", encoding="utf-8") as f:
            data = json.load(f)

    config = RerankConfig(top_fraction=args.top_fraction, top_k=args.top_k, fusion_method=args.fusion_method)
    node = RerankerNode(config)
    result = node.rerank(data, args.query)

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(result.model_dump(), f, indent=2, ensure_ascii=False)

    print(f"Reranked {result.total_candidates} candidate(s) -> kept top {result.returned_count} "
          f"(fusion={result.fusion_method}). Saved to {args.output}")
    print(json.dumps(result.model_dump(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------------------
# POSSIBLE EXTENSIONS (not implemented, to keep this module focused)
# ---------------------------------------------------------------------------
# - Diversity / de-duplication (e.g. Maximal Marginal Relevance) as a final
#   pass over the kept set, so near-duplicate grants don't crowd out the
#   top 10% at the expense of variety.
# - A learned fusion layer (e.g. logistic regression over the same signals)
#   once click/apply feedback is available, instead of hand-set weights.
# - Per-category weight profiles (e.g. events might want a heavier recency
#   weight than grants) rather than one global `weights` dict.
