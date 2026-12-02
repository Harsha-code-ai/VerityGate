
"""Claim verification: sentence-level NLI + relevance gating + deterministic quantity checks.

NLI direction: premise = an evidence SENTENCE from the PDF, hypothesis = the claim.

Decision procedure:
1. Select the most relevant evidence sentences.
2. SUPPORT requires relevance, strong entailment and quantity agreement.
3. CONTRADICT requires strict relevance and strong contradiction or a hard conflict.
4. Otherwise, the claim is NOT_ESTABLISHED.

A SUPPORTED label means the evidence supports the claim according to the
model and deterministic checks. It does not mean the claim is true in the
real world.
"""

from __future__ import annotations

import json
import logging
import math
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol

import httpx

from .claims import ParsedClaim
from .evidence import (
    EvidenceUnit,
    Relevance,
    build_units,
    profile_claim,
    relevance,
)
from .numeric import QuantityCheck, compare_quantities
from .retrieval import Passage
from .textutils import direction_of

log = logging.getLogger(__name__)

SUPPORTED, CONTRADICTED, NOT_ESTABLISHED = (
    "SUPPORTED",
    "CONTRADICTED",
    "NOT_ESTABLISHED",
)


@dataclass
class NLIScores:
    entailment: float
    contradiction: float
    neutral: float
    truncated: bool = False


class NLIModel(Protocol):
    def predict(self, pairs: list[tuple[str, str]]) -> list[NLIScores]:
        """Pairs contain (premise/evidence sentence, hypothesis/claim)."""


_KNOWN_ORDERS = [
    ("cross-encoder/nli", ["contradiction", "entailment", "neutral"]),
    ("moritzlaurer", ["entailment", "neutral", "contradiction"]),
    ("bart-large-mnli", ["contradiction", "neutral", "entailment"]),
    ("roberta-large-mnli", ["contradiction", "neutral", "entailment"]),
]

_LABEL_WORDS = {
    "entailment": "entail",
    "contradiction": "contradict",
    "neutral": "neutral",
}


def resolve_nli_labels(
    id2label: Mapping[int, str],
    model_name: str,
    override: str = "",
) -> dict[str, int]:
    """Safely map NLI labels to model output indices."""
    n = len(id2label)

    if override.strip():
        order = [x.strip().lower() for x in override.split(",")]
        if sorted(order) != sorted(_LABEL_WORDS) or n != 3:
            raise RuntimeError(
                "NLI_LABEL_ORDER must list entailment, contradiction "
                "and neutral once each."
            )
        return {name: i for i, name in enumerate(order)}

    names = {int(i): str(v).lower() for i, v in id2label.items()}
    found: dict[str, int] = {}

    for idx, name in names.items():
        for label, word in _LABEL_WORDS.items():
            if word in name and not name.startswith("not"):
                found[label] = idx

        if name.replace("-", "_") in {
            "not_entailment",
            "non_entailment",
        }:
            found["neutral"] = idx

    if "entailment" in found and (
        "contradiction" in found or n == 2
    ):
        if n == 3 and "neutral" not in found:
            raise RuntimeError(
                f"NLI labels {sorted(names.values())} lack 'neutral'."
            )
        return found

    lowered = model_name.lower()

    for key, order in _KNOWN_ORDERS:
        if key in lowered and n == 3:
            return {name: i for i, name in enumerate(order)}

    raise RuntimeError(
        f"Cannot determine NLI labels for model '{model_name}' "
        f"(labels: {sorted(names.values())}). "
        "Set NLI_LABEL_ORDER if necessary."
    )


_PROBES = [
    (
        "The company opened its Lisbon office on 15 June 2019.",
        "The Lisbon office opened in 2019.",
        "entailment",
    ),
    (
        "The company opened its Lisbon office on 15 June 2019.",
        "The company has never had an office in Lisbon.",
        "contradiction",
    ),
]


class TransformersNLI:
    """Local cross-encoder NLI classifier."""

    def __init__(
        self,
        model_name: str,
        label_order: str = "",
        max_length: int = 512,
    ):
        self.model_name = model_name
        self.label_order = label_order
        self.max_length = max_length
        self._tok = None
        self._model = None
        self._labels: dict[str, int] = {}
        self._lock = threading.Lock()

    def _load(self) -> None:
        with self._lock:
            if self._model is not None:
                return

            try:
                import torch
                from transformers import (
                    AutoModelForSequenceClassification,
                    AutoTokenizer,
                )
            except ImportError as exc:
                raise RuntimeError(
                    "transformers/torch are not installed."
                ) from exc

            torch.set_num_threads(1)
            torch.set_num_interop_threads(1)

            log.info(
                "Loading NLI model %s in low-memory mode",
                self.model_name,
            )

            tok = AutoTokenizer.from_pretrained(self.model_name)
            model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name
            ).eval()

            labels = resolve_nli_labels(
                model.config.id2label,
                self.model_name,
                self.label_order,
            )

            self._tok = tok
            self._model = model
            self._labels = labels

            try:
                self.self_test()
            except Exception:
                self._model = None
                self._tok = None
                self._labels = {}
                raise

    def _probabilities(
        self,
        pairs: list[tuple[str, str]],
    ) -> tuple[list[list[float]], list[bool]]:
        import torch

        probs: list[list[float]] = []
        truncated: list[bool] = []

        for premise, hypothesis in pairs:
            enc = self._tok(
                [premise],
                [hypothesis],
                padding=True,
                truncation="only_first",
                max_length=self.max_length,
                return_tensors="pt",
            )

            full = self._tok(
                premise,
                hypothesis,
                truncation=False,
            )["input_ids"]

            truncated.append(len(full) > self.max_length)

            with torch.inference_mode():
                logits = self._model(**enc).logits
                probs.extend(torch.softmax(logits, dim=-1).tolist())

        return probs, truncated

    def _to_scores(
        self,
        row: list[float],
        truncated: bool,
    ) -> NLIScores:
        labels = self._labels

        return NLIScores(
            entailment=row[labels["entailment"]],
            contradiction=(
                row[labels["contradiction"]]
                if "contradiction" in labels
                else 0.0
            ),
            neutral=row[labels["neutral"]],
            truncated=truncated,
        )

    def self_test(self) -> None:
        """Check that the model label mapping is correct."""
        probs, _ = self._probabilities(
            [(p, h) for p, h, _ in _PROBES]
        )

        for (_, _, expected), row in zip(_PROBES, probs):
            if (
                expected == "contradiction"
                and "contradiction" not in self._labels
            ):
                continue

            best = max(
                self._labels,
                key=lambda name: row[self._labels[name]],
            )

            if best != expected:
                raise RuntimeError(
                    f"NLI label self-test failed for "
                    f"'{self.model_name}': expected '{expected}', "
                    f"but got '{best}'. Check NLI_LABEL_ORDER."
                )

    def predict(
        self,
        pairs: list[tuple[str, str]],
    ) -> list[NLIScores]:
        if not pairs:
            return []

        self._load()
        probs, truncated = self._probabilities(pairs)

        return [
            self._to_scores(row, was_truncated)
            for row, was_truncated in zip(probs, truncated)
        ]


class CloudflareNLI:
    """Cloudflare Workers AI chat-model based NLI classifier.

    IMPORTANT:
    These are model-generated heuristic scores, not calibrated NLI
    probabilities. Validate them against a labelled evaluation dataset
    before relying on the existing probability thresholds.
    """

    SYSTEM_PROMPT = """
You are a strict natural language inference classifier.

Compare the evidence sentence with the claim.

Return exactly one JSON object with these three numeric fields:
{
  "entailment": 0.0,
  "contradiction": 0.0,
  "neutral": 1.0
}

Rules:
- entailment: the evidence directly supports the complete claim.
- contradiction: the evidence directly conflicts with the claim.
- neutral: the evidence neither proves nor directly contradicts the claim.
- Do not use outside knowledge.
- Do not assume missing information.
- Do not treat a related topic as proof.
- Pay attention to dates, numbers, names, units and direction of change.
- If the evidence does not state an important detail, prefer neutral.
- The three scores must be between 0 and 1 and sum to 1.
- Be conservative when evidence is incomplete or ambiguous.
- Return JSON only, without Markdown.
""".strip()

    def __init__(
        self,
        account_id: str,
        api_token: str,
        model_name: str = "@cf/zai-org/glm-4.7-flash",
        base_url: str = "https://api.cloudflare.com/client/v4/accounts",
        timeout: float = 60.0,
    ):
        if not account_id or not api_token:
            raise RuntimeError(
                "Cloudflare NLI requires CF_ACCOUNT_ID and CF_API_TOKEN."
            )

        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Cloudflare NLI timeout must be positive.")

        self.model_name = model_name
        self.endpoint = (
            f"{base_url.rstrip('/')}/{account_id.strip()}"
            "/ai/v1/chat/completions"
        )
        self.api_token = api_token.strip()
        self.timeout = timeout

    @staticmethod
    def _extract_json(content: str) -> dict:
        """Extract one JSON object, allowing harmless surrounding text."""
        content = content.strip()

        if content.startswith("```"):
            content = content.split("\n", 1)[-1]
            content = content.rsplit("```", 1)[0].strip()

        decoder = json.JSONDecoder()

        for index, character in enumerate(content):
            if character != "{":
                continue

            try:
                value, _ = decoder.raw_decode(content[index:])
            except json.JSONDecodeError:
                continue

            if isinstance(value, dict):
                return value

        raise RuntimeError(
            "Cloudflare NLI response did not contain a valid JSON object."
        )

    @staticmethod
    def _get_content(result: dict) -> str:
        """Read chat completion text and report empty responses clearly."""
        try:
            choices = result["choices"]
            message = choices[0]["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(
                "Cloudflare returned an unexpected chat response."
            ) from exc

        content = message.get("content")

        if isinstance(content, str) and content.strip():
            return content.strip()

        if isinstance(content, list):
            parts = []
            for part in content:
                if isinstance(part, str):
                    parts.append(part)
                elif isinstance(part, dict):
                    value = part.get("text")
                    if isinstance(value, str):
                        parts.append(value)

            combined = "".join(parts).strip()
            if combined:
                return combined

        finish_reason = choices[0].get("finish_reason", "unknown")
        raise RuntimeError(
            "Cloudflare returned no text content for the NLI response "
            f"(finish_reason={finish_reason})."
        )

    def _classify(
        self,
        premise: str,
        hypothesis: str,
    ) -> NLIScores:
        user_prompt = (
            "EVIDENCE SENTENCE:\n"
            f"{premise}\n\n"
            "CLAIM:\n"
            f"{hypothesis}"
        )

        try:
            response = httpx.post(
                self.endpoint,
                headers={
                    "Authorization": f"Bearer {self.api_token}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.model_name,
                    "messages": [
                        {
                            "role": "system",
                            "content": self.SYSTEM_PROMPT,
                        },
                        {
                            "role": "user",
                            "content": user_prompt,
                        },
                    ],
                    "max_completion_tokens": 256,
                    "chat_template_kwargs": {
                        "enable_thinking": False
                    },
                },
                timeout=self.timeout,
            )
            response.raise_for_status()

        except httpx.TimeoutException as exc:
            raise RuntimeError(
                "Cloudflare NLI request timed out."
            ) from exc
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            body = exc.response.text[:500]
            raise RuntimeError(
                f"Cloudflare NLI returned HTTP {status}: {body}"
            ) from exc
        except httpx.RequestError as exc:
            raise RuntimeError(
                "Could not connect to Cloudflare Workers AI."
            ) from exc

        try:
            result = response.json()
        except ValueError as exc:
            raise RuntimeError(
                "Cloudflare returned a non-JSON API response."
            ) from exc

        content = self._get_content(result)
        scores = self._extract_json(content)

        required = ("entailment", "contradiction", "neutral")
        values = []

        for name in required:
            value = scores.get(name)

            if isinstance(value, bool) or not isinstance(
                value, (int, float)
            ):
                raise RuntimeError(
                    f"Cloudflare NLI returned an invalid '{name}' score."
                )

            value = float(value)

            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise RuntimeError(
                    f"Cloudflare NLI returned an out-of-range '{name}' score."
                )

            values.append(value)

        total = sum(values)

        if total <= 0 or abs(total - 1.0) > 0.05:
            raise RuntimeError(
                "Cloudflare NLI scores do not sum to approximately 1."
            )

        entailment, contradiction, neutral = (
            value / total for value in values
        )

        return NLIScores(
            entailment=entailment,
            contradiction=contradiction,
            neutral=neutral,
        )

    def predict(
        self,
        pairs: list[tuple[str, str]],
    ) -> list[NLIScores]:
        if not pairs:
            return []

        results: list[NLIScores] = []

        for premise, hypothesis in pairs:
            try:
                results.append(
                    self._classify(premise, hypothesis)
                )
            except Exception:
                log.exception(
                    "Cloudflare NLI classification failed."
                )
                raise

        return results


@dataclass
class EvidenceItem:
    chunk_id: str
    page: int
    text: str
    entailment: float
    contradiction: float
    cited_by_model: bool
    role: str = "related"
    relevance: float = 0.0
    context: str = ""
    note: str = ""


@dataclass
class ClaimResult:
    text: str
    status: str
    reason: str
    cited_ids: list[str]
    evidence: list[EvidenceItem] = field(default_factory=list)
    best_entailment: float = 0.0
    best_contradiction: float = 0.0
    citation_valid: bool = False
    warnings: list[str] = field(default_factory=list)
    reason_code: str = ""
    conflict: bool = False
    considered: int = 0


@dataclass
class VerifierConfig:
    entail_thr: float = 0.80
    contra_thr: float = 0.85
    conflict_thr: float = 0.90
    max_units: int = 6
    min_coverage: float = 0.50
    min_support_coverage: float = 0.30
    min_similarity: float = 0.50
    min_focus: float = 0.50
    neutral_gate: float = 0.80
    anchor_df: float = 0.50
    rare_df: float = 0.10


@dataclass
class _Scored:
    unit: EvidenceUnit
    rel: Relevance
    nli: NLIScores
    qc: QuantityCheck
    polarity_conflict: bool
    strict: bool
    related: bool


class ClaimVerifier:
    def __init__(
        self,
        nli: NLIModel,
        entail_thr: float = 0.80,
        contra_thr: float = 0.85,
        max_units: int = 6,
        *,
        embedder=None,
        config: VerifierConfig | None = None,
    ):
        self.nli = nli
        self.embedder = embedder
        self.cfg = config or VerifierConfig(
            entail_thr=entail_thr,
            contra_thr=contra_thr,
            max_units=max_units,
        )

    def verify(
        self,
        claim: str,
        cited_ids: list[str],
        id_map: dict[str, Passage],
        passages: list[Passage],
        term_df: Mapping[str, float] | None = None,
    ) -> ClaimResult:
        return self.verify_claims(
            [ParsedClaim(claim, cited_ids)],
            id_map,
            passages,
            term_df,
        )[0]

    def verify_claims(
        self,
        claims: Sequence[ParsedClaim],
        id_map: dict[str, Passage],
        passages: list[Passage],
        term_df: Mapping[str, float] | None = None,
    ) -> list[ClaimResult]:
        if not claims:
            return []

        cfg = self.cfg

        cited_all = {
            id_map[c].chunk_id
            for cl in claims
            for c in cl.cited
            if c in id_map
        }

        units = build_units(passages, cited_all)
        sims = self._similarities(
            [c.text for c in claims],
            units,
        )

        plans: list[list[tuple[EvidenceUnit, Relevance]]] = []
        profiles = []

        for ci, cl in enumerate(claims):
            prof = profile_claim(
                cl.text,
                term_df,
                cfg.anchor_df,
                cfg.rare_df,
            )
            profiles.append(prof)

            cited_here = {
                id_map[c].chunk_id
                for c in cl.cited
                if c in id_map
            }

            scored = []

            for ui, unit in enumerate(units):
                r = relevance(
                    prof,
                    unit,
                    sims[ci][ui] if sims is not None else None,
                )

                if unit.chunk_id in cited_here:
                    r.score = min(r.score + 0.1, 1.0)

                scored.append((unit, r))

            scored.sort(
                key=lambda item: item[1].score,
                reverse=True,
            )

            plans.append([
                item
                for item in scored[: cfg.max_units]
                if item[1].score > 0.0
            ])

        pairs = [
            (unit.premise, cl.text)
            for cl, plan in zip(claims, plans)
            if not cl.problem
            for unit, _ in plan
        ]

        predicted = self.nli.predict(pairs)

        if len(predicted) != len(pairs):
            raise RuntimeError(
                "NLI model returned a different number of scores "
                "than the number of evidence/claim pairs."
            )

        scores = iter(predicted)
        results: list[ClaimResult] = []

        for cl, prof, plan in zip(claims, profiles, plans):
            warnings = self._citation_warnings(cl, id_map)

            if cl.problem:
                results.append(
                    ClaimResult(
                        cl.text,
                        NOT_ESTABLISHED,
                        cl.problem,
                        cl.cited,
                        warnings=warnings,
                        reason_code="incomplete_claim",
                    )
                )
                continue

            scored_units = []

            for unit, rel in plan:
                nli = next(scores)
                scored_units.append(
                    self._score(cl, unit, rel, nli, prof)
                )

            results.append(
                self._decide(
                    cl,
                    scored_units,
                    id_map,
                    warnings,
                    len(plan),
                )
            )

        return results

    def _similarities(
        self,
        claim_texts: list[str],
        units: list[EvidenceUnit],
    ) -> list[list[float]] | None:
        if self.embedder is None or not units or not claim_texts:
            return None

        try:
            vecs = self.embedder.embed(
                claim_texts + [unit.text for unit in units]
            )
        except Exception as exc:
            log.warning(
                "Embedding for relevance failed (%s); "
                "using lexical relevance only",
                type(exc).__name__,
            )
            return None

        cv = vecs[: len(claim_texts)]
        uv = vecs[len(claim_texts):]

        return [
            [
                sum(a * b for a, b in zip(c, u))
                for u in uv
            ]
            for c in cv
        ]

    def _score(
        self,
        cl: ParsedClaim,
        unit: EvidenceUnit,
        rel: Relevance,
        nli: NLIScores,
        prof,
    ) -> _Scored:
        cfg = self.cfg

        if nli.truncated:
            nli = NLIScores(0.0, 0.0, 1.0, True)

        sim_ok = (
            rel.similarity is not None
            and rel.similarity >= cfg.min_similarity
        )

        related = (
            rel.coverage >= cfg.min_support_coverage
            or sim_ok
        )

        strict = (
            rel.anchors_present
            and (rel.coverage >= cfg.min_coverage or sim_ok)
            and rel.focus_coverage >= cfg.min_focus
        )

        qc = compare_quantities(
            cl.text,
            unit.text,
            unit.context,
        )

        claim_dir = direction_of(cl.text)
        unit_dir = direction_of(unit.text)

        polarity = (
            len(claim_dir) == 1
            and len(unit_dir) == 1
            and claim_dir != unit_dir
        )

        return _Scored(
            unit,
            rel,
            nli,
            qc,
            polarity,
            strict,
            related,
        )

    def _citation_warnings(
        self,
        cl: ParsedClaim,
        id_map: dict[str, Passage],
    ) -> list[str]:
        warnings = []

        if cl.cited and any(c not in id_map for c in cl.cited):
            warnings.append(
                "The answer cited an excerpt id that was not provided."
            )

        if not cl.cited:
            warnings.append(
                "The claim carried no citation marker."
            )

        return warnings

    def _item(
        self,
        s: _Scored,
        role: str,
    ) -> EvidenceItem:
        note = ""

        if role == "contradicting" and s.qc.has_conflict:
            note = "Quantity check: " + s.qc.describe_conflict()
        elif role == "contradicting" and s.polarity_conflict:
            note = (
                "The evidence describes the opposite direction of change."
            )
        elif role == "supporting" and s.qc.notes:
            note = "; ".join(s.qc.notes)

        return EvidenceItem(
            s.unit.chunk_id,
            s.unit.page,
            s.unit.text,
            round(s.nli.entailment, 4),
            round(s.nli.contradiction, 4),
            s.unit.cited,
            role,
            round(s.rel.score, 4),
            (
                s.unit.context
                if s.unit.context != s.unit.text
                else ""
            ),
            note,
        )

    def _decide(
        self,
        cl: ParsedClaim,
        scored: list[_Scored],
        id_map: dict[str, Passage],
        warnings: list[str],
        considered: int,
    ) -> ClaimResult:
        cfg = self.cfg

        def hard_conflict(s: _Scored) -> bool:
            same_amount_other_currency = any(
                why.startswith("currency differs")
                for _, _, why in s.qc.conflicts
            )

            return (
                (s.qc.has_conflict or s.polarity_conflict)
                and (
                    s.nli.neutral < cfg.neutral_gate
                    or same_amount_other_currency
                )
            )

        supporting = [
            s for s in scored
            if (
                s.related
                and s.rel.identifiers_present
                and s.nli.entailment >= cfg.entail_thr
                and s.nli.entailment > s.nli.contradiction
                and s.qc.ok
                and not s.polarity_conflict
            )
        ]

        contradicting = [
            s for s in scored
            if (
                s.strict
                and not any(s is x for x in supporting)
                and not s.qc.period_mismatch
                and (
                    (
                        s.nli.contradiction >= cfg.contra_thr
                        and s.nli.contradiction > s.nli.entailment
                    )
                    or hard_conflict(s)
                )
            )
        ]

        supporting.sort(
            key=lambda s: (
                s.unit.cited,
                s.nli.entailment,
            ),
            reverse=True,
        )

        contradicting.sort(
            key=lambda s: (
                s.nli.contradiction,
                s.qc.has_conflict,
            ),
            reverse=True,
        )

        evidence = (
            [self._item(s, "supporting") for s in supporting[:3]]
            + [self._item(s, "contradicting") for s in contradicting[:3]]
        )

        shown = {
            id(s)
            for s in supporting[:3] + contradicting[:3]
        }

        related_rest = sorted(
            (
                s for s in scored
                if id(s) not in shown and s.related
            ),
            key=lambda s: s.rel.score,
            reverse=True,
        )

        evidence += [
            self._item(s, "related")
            for s in related_rest[:2]
        ]

        best_ent = max(
            (s.nli.entailment for s in scored),
            default=0.0,
        )

        best_con = max(
            (
                s.nli.contradiction
                for s in scored
                if s.strict
            ),
            default=0.0,
        )

        def result(
            status: str,
            reason: str,
            code: str,
            conflict: bool = False,
            citation_valid: bool = False,
        ) -> ClaimResult:
            return ClaimResult(
                cl.text,
                status,
                reason,
                cl.cited,
                evidence,
                best_ent,
                best_con,
                citation_valid,
                warnings,
                code,
                conflict,
                considered,
            )

        if supporting:
            top = supporting[0]

            hard = [
                s for s in contradicting
                if s.nli.contradiction >= cfg.conflict_thr
            ]

            if hard:
                bad = hard[0]

                return result(
                    NOT_ESTABLISHED,
                    (
                        f"The document is inconsistent about this: "
                        f"page {top.unit.page} supports the claim, "
                        f"but page {bad.unit.page} appears to contradict it. "
                        "Neither is treated as verified."
                    ),
                    "conflict",
                    conflict=True,
                )

            valid = top.unit.cited

            if not valid:
                warnings.append(
                    "Supported by a passage the answer did not cite; "
                    "shown page is the verified source."
                )

            if contradicting:
                warnings.append(
                    f"A weaker contradiction signal on page "
                    f"{contradicting[0].unit.page} was ignored because "
                    "stronger, directly relevant evidence supports the claim."
                )

            return result(
                SUPPORTED,
                (
                    f"Page {top.unit.page} states this "
                    f"(entailment {top.nli.entailment:.2f})."
                ),
                "supported",
                citation_valid=valid,
            )

        if contradicting:
            bad = contradicting[0]

            if bad.qc.has_conflict:
                why = (
                    f"Page {bad.unit.page}: "
                    f"{bad.qc.describe_conflict()}."
                )
                return result(
                    CONTRADICTED,
                    why[0].upper() + why[1:],
                    "contradicted_quantity",
                )

            if (
                bad.polarity_conflict
                and not bad.qc.has_conflict
                and bad.nli.contradiction < cfg.contra_thr
            ):
                return result(
                    CONTRADICTED,
                    (
                        f"Page {bad.unit.page} describes the opposite "
                        "direction of change."
                    ),
                    "contradicted_direction",
                )

            return result(
                CONTRADICTED,
                (
                    f"A passage on page {bad.unit.page} contradicts "
                    f"the claim (model score "
                    f"{bad.nli.contradiction:.2f})."
                ),
                "contradicted_nli",
            )

        if not scored:
            return result(
                NOT_ESTABLISHED,
                "No evidence passages were available.",
                "no_relevant_evidence",
            )

        related = [
            s for s in scored
            if s.related
        ]

        if not related:
            return result(
                NOT_ESTABLISHED,
                "No retrieved passage is about what this claim says.",
                "no_relevant_evidence",
            )

        entailing = [
            s for s in related
            if (
                s.nli.entailment >= cfg.entail_thr
                and s.nli.entailment > s.nli.contradiction
            )
        ]

        if entailing:
            miss = next(
                (s for s in entailing if s.qc.missing),
                None,
            )

            if miss is not None:
                q = miss.qc.missing[0]

                return result(
                    NOT_ESTABLISHED,
                    (
                        f"A passage on page {miss.unit.page} is related, "
                        f"but it does not state '{q.raw}' from the claim."
                    ),
                    "quantity_not_stated",
                )

        return result(
            NOT_ESTABLISHED,
            "Related passages exist, but none of them clearly states this claim.",
            "neutral_evidence",
        )
