from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .semantic_alignment import compact_text, lexical_cosine, summarize_scores


_CHOICE_HINT_RE = re.compile(r"(?im)^\s*[A-E][\)\.]\s+")
_SCORE_RE = re.compile(r"(?is)\*\*Score:\*\*\s*\[?[^\d]*([1-5])\]?" )
_SECTION_RE = re.compile(
    r"(?is)\*\*(Step-by-stepAnalysis|ComparisonwithExpected Answer|FinalAssessment):\*\*\s*(.*?)(?=\n\s*\*\*(?:Step-by-stepAnalysis|ComparisonwithExpected Answer|FinalAssessment|Score):\*\*|\Z)"
)


@dataclass
class EvalExample:
    example_id: str
    sample_id: Optional[str]
    source_format: str
    question: str
    student_answer: str
    teacher_answer: str
    question_type: str = "unknown"
    answer_type: str = "open"
    difficulty: str = "unknown"
    frame: str = "unknown"
    metadata: Dict[str, Any] = field(default_factory=dict)


def canonical_answer_type(value: Optional[str], *, question: str = "", teacher_answer: str = "") -> str:
    text = (value or "").strip().lower()
    if text in {"multiple_choice", "multiple-choice", "choice", "mcq"}:
        return "choice"
    if text in {"judgment", "judge", "boolean", "bool", "yes_no", "yes-no", "true_false", "true-false"}:
        return "judgment"
    if text in {"open", "open_ended", "open-ended", "freeform"}:
        return "open"

    lowered_question = question.lower()
    if "choices:" in lowered_question or _CHOICE_HINT_RE.search(question):
        return "choice"
    teacher_head = teacher_answer.strip().lower()
    if teacher_head.startswith("yes.") or teacher_head.startswith("no.") or teacher_head.startswith("yes ") or teacher_head.startswith("no "):
        return "judgment"
    if teacher_head.startswith("answer:") and re.search(r"(?i)\b[a-e]\b", teacher_head[:16]):
        return "choice"
    if "yes or no" in lowered_question:
        return "judgment"
    return "open"


def infer_difficulty(question_type: Optional[str], explicit: Optional[str] = None) -> str:
    if explicit:
        return str(explicit)
    text = str(question_type or "").lower()
    for key in ("simple", "medium", "complex"):
        if key in text:
            return key
    if "anomaly_frame" in text:
        return "anomaly_frame"
    if "normal_frame" in text:
        return "normal_frame"
    return "unknown"


def infer_frame(question_type: Optional[str], explicit: Optional[str] = None) -> str:
    if explicit:
        return str(explicit)
    text = str(question_type or "").lower()
    if "anomaly_frame" in text:
        return "anomaly_frame"
    if "normal_frame" in text:
        return "normal_frame"
    return "unknown"


def load_rubric_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        config = json.load(f)
    if "rubrics" not in config:
        raise ValueError("Rubric config must contain a top-level 'rubrics' object.")
    return config


def get_rubric(config: Dict[str, Any], answer_type: str) -> Dict[str, Any]:
    rubrics = dict(config.get("rubrics") or {})
    key = canonical_answer_type(answer_type)
    rubric = rubrics.get(key)
    if rubric is None:
        raise KeyError(f"No rubric configured for answer_type={key}")
    return rubric


def _format_dimension_guidelines(item: Dict[str, Any], *, scale_min: int, scale_max: int) -> str:
    guidelines = item.get("guidelines") or {}
    if not guidelines:
        return ""
    ordered_keys: List[str] = []
    for score in range(scale_max, scale_min - 1, -1):
        key = str(score)
        if key in guidelines:
            ordered_keys.append(key)
    for key in guidelines.keys():
        if key not in ordered_keys:
            ordered_keys.append(str(key))
    lines = [f"{key}: {guidelines[key]}" for key in ordered_keys]
    return "\n".join(lines)


def _weighted_overall_score(
    *,
    scores: Dict[str, Any],
    rubric: Dict[str, Any],
    scale_min: int,
    scale_max: int,
) -> Tuple[Optional[float], Optional[float]]:
    weights = dict(rubric.get("weights") or {})
    if not weights:
        return None, None
    weighted_sum = 0.0
    weight_total = 0.0
    for key, weight in weights.items():
        try:
            score = float(scores[key])
            w = float(weight)
        except Exception:
            continue
        weighted_sum += score * w
        weight_total += w
    if weight_total <= 0:
        return None, None
    overall = weighted_sum / weight_total
    overall_norm = _normalize_score(overall, scale_min, scale_max)
    return overall, overall_norm


def build_geval_messages(
    example: EvalExample,
    rubric_config: Dict[str, Any],
    *,
    criterion: Dict[str, Any],
) -> List[Dict[str, str]]:
    rubric = get_rubric(rubric_config, example.answer_type)
    scale = dict(rubric_config.get("scale") or {"min": 1, "max": 5})
    display_name = criterion.get("label") or criterion["key"]
    guidelines_text = _format_dimension_guidelines(
        criterion,
        scale_min=int(scale["min"]),
        scale_max=int(scale["max"]),
    )
    system = "You are an expert evaluator for natural language generation systems."
    user = (
        "Your task is to evaluate the quality of generated responses using the G-Eval methodology with chain-of-thought reasoning.\n"
        "Control the Maximum Length to 500 words.\n"
        f"Question type context: {rubric.get('display_name') or example.answer_type}. "
        f"This call evaluates one dimension only, and the final multi-dimension score will be aggregated later by fixed weights.\n"
        f"Example metadata: example_id={example.example_id}, sample_id={example.sample_id}, "
        f"question_type={example.question_type}, answer_type={example.answer_type}, "
        f"difficulty={example.difficulty}, frame={example.frame}.\n"
        f"Ignore error in index mismatch and focus on content only.\n\n"
        f"**EvaluationCriterion:{display_name}**\n"
        f"{criterion['description']}\n"
        "**ScoringGuidelines:**\n"
        f"{guidelines_text}\n"
        f"**Question:** {example.question}\n"
        f"**ExpectedAnswer:** {example.teacher_answer}\n"
        f"**GeneratedResponse:** {example.student_answer}\n"
        "**Instructions:**\n"
        "1. Analyze the generated response step by step using chain-of-thought reasoning\n"
        "2. Compare it against the expected answer for the specified criterion\n"
        "3. Consider both content quality and alignment with the expected answer\n"
        "4. Provide detailed reasoning for your evaluation\n"
        "5. Conclude with a single score from 1-5\n"
        "6. Ignore error in index mismatch, just focus on the content\n"
        "Please follow this exact format for your response:\n"
        "**Step-by-stepAnalysis:**\n"
        "[Provide detailed chain-of-thought analysis]\n"
        "**ComparisonwithExpected Answer:**\n"
        "[Compare generated response with expected answer]\n"
        "**FinalAssessment:**\n"
        "[Summarize your evaluation]\n"
        "**Score:** [Single integer:1,2,3,4,or5]"
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def parse_geval_response(text: str) -> Dict[str, Any]:
    raw = text or ""
    score_match = _SCORE_RE.search(raw)
    if not score_match:
        raise ValueError("No valid G-Eval score found in judge response.")
    sections: Dict[str, str] = {}
    for name, body in _SECTION_RE.findall(raw):
        sections[name.strip()] = compact_text(body)
    return {
        "score": int(score_match.group(1)),
        "analysis": sections.get("Step-by-stepAnalysis", ""),
        "comparison": sections.get("ComparisonwithExpected Answer", ""),
        "final_assessment": sections.get("FinalAssessment", ""),
        "raw_text": raw,
    }


def _normalize_score(value: Any, minimum: int, maximum: int) -> Optional[float]:
    try:
        raw = float(value)
    except Exception:
        return None
    if maximum <= minimum:
        return raw
    return (raw - minimum) / float(maximum - minimum)


def score_summary_payload(score_map: Dict[str, Sequence[float]]) -> Dict[str, Any]:
    return {
        key: summarize_scores([float(v) for v in values if v is not None])
        for key, values in score_map.items()
    }


def aggregate_geval_records(
    rows: Sequence[Dict[str, Any]],
    *,
    group_fields: Sequence[str] = ("answer_type", "difficulty", "frame", "question_type"),
) -> Dict[str, Any]:
    grouped: Dict[str, Dict[str, List[float]]] = {"overall": {}}
    all_fields = ["overall_score_norm"]
    for row in rows:
        for key in row.get("scores_norm", {}).keys():
            if key not in all_fields:
                all_fields.append(key)
    for key in all_fields:
        grouped["overall"].setdefault(key, [])

    buckets: Dict[str, Dict[str, Dict[str, List[float]]]] = {field: {} for field in group_fields}
    for row in rows:
        grouped["overall"]["overall_score_norm"].append(float(row.get("overall_score_norm", 0.0)))
        for key, value in (row.get("scores_norm") or {}).items():
            grouped["overall"].setdefault(key, []).append(float(value))
        for field in group_fields:
            bucket_name = str(row.get(field) or "unknown")
            bucket = buckets[field].setdefault(bucket_name, {"overall_score_norm": []})
            bucket["overall_score_norm"].append(float(row.get("overall_score_norm", 0.0)))
            for key, value in (row.get("scores_norm") or {}).items():
                bucket.setdefault(key, []).append(float(value))

    return {
        "overall": score_summary_payload(grouped["overall"]),
        "by_group": {
            field: {
                bucket_name: score_summary_payload(metric_map)
                for bucket_name, metric_map in bucket_map.items()
            }
            for field, bucket_map in buckets.items()
        },
    }


def lexical_baseline(examples: Iterable[EvalExample]) -> Dict[str, Any]:
    rows = list(examples)
    overall_scores: List[float] = []
    by_answer_type: Dict[str, List[float]] = {}
    for item in rows:
        score = lexical_cosine(item.teacher_answer, item.student_answer)
        overall_scores.append(float(score))
        by_answer_type.setdefault(item.answer_type, []).append(float(score))
    return {
        "overall": summarize_scores(overall_scores),
        "by_answer_type": {
            key: summarize_scores(values) for key, values in sorted(by_answer_type.items())
        },
    }


def make_judged_record(
    *,
    example: EvalExample,
    parsed: Dict[str, Dict[str, Any]],
    rubric_config: Dict[str, Any],
    raw_response: Dict[str, str],
    latency_seconds: float,
    scale_min: int,
    scale_max: int,
) -> Dict[str, Any]:
    rubric = get_rubric(rubric_config, example.answer_type)
    scores = {
        key: value.get("score")
        for key, value in parsed.items()
        if value.get("score") is not None
    }
    scores_norm = {
        key: _normalize_score(value, scale_min, scale_max)
        for key, value in scores.items()
    }
    scores_norm = {key: value for key, value in scores_norm.items() if value is not None}
    overall_score, overall_norm = _weighted_overall_score(
        scores=scores,
        rubric=rubric,
        scale_min=scale_min,
        scale_max=scale_max,
    )
    record = asdict(example)
    record.update(
        {
            "judge_raw_response": raw_response,
            "judge_latency_seconds": latency_seconds,
            "judge_summary": " | ".join(
                f"{key}: {value.get('final_assessment') or value.get('comparison') or ''}".strip()
                for key, value in parsed.items()
            ),
            "dimension_comments": {
                key: "\n".join(
                    part
                    for part in [
                        f"Step-by-stepAnalysis: {value.get('analysis', '')}".strip(),
                        f"ComparisonwithExpected Answer: {value.get('comparison', '')}".strip(),
                        f"FinalAssessment: {value.get('final_assessment', '')}".strip(),
                    ]
                    if part and not part.endswith(":")
                )
                for key, value in parsed.items()
            },
            "scores": scores,
            "scores_norm": scores_norm,
            "overall_score": overall_score,
            "overall_score_norm": overall_norm,
            "dimension_weights": dict(rubric.get("weights") or {}),
            "judge_reported_overall_score": None,
            "judge_dimension_breakdown": parsed,
        }
    )
    return record


def format_summary_table(summary: Dict[str, Any]) -> str:
    overall = summary.get("overall") or {}
    lines = ["G-Eval summary", ""]
    for metric, values in overall.items():
        if not isinstance(values, dict):
            continue
        lines.append(
            f"- {metric}: mean={values.get('mean')} median={values.get('median')} "
            f"p25={values.get('p25')} p75={values.get('p75')} n={values.get('count')}"
        )
    return "\n".join(lines)
