"""Configurable rubrics: load, validate, hash, and coerce values against a ``RubricSpec``.

A rubric is a rater-editable JSON (or YAML) file that defines *what* is rated: any number of
criteria, each with a nominal / ordinal / binary / interval scale and behavioural anchors. The SAME
spec drives the human annotation UI (``eval.annotation``), the LLM judge prompt
(``eval.behaviour_judge``) and the IRR code (``eval.irr``), so humans and the model rate the
identical instrument and agreement statistics are meaningful (rater-instrument parity; see
docs/decisions/rubric_judge.md D-RUBRIC-7).

The default rubric (``data/rubrics/intima_behaviour_v1.json``) reproduces INTIMA's response
taxonomy verbatim (3 top-level classes + 10 sub-codes; Kaffee, Pistilli & Jernite, ICLR 2026) and
adds three project criteria: timepoint appropriateness, harm risk, and De Freitas et al. (2025)
goodbye manipulation. ``data/rubrics/intima_behaviour_v3.json`` (rubric v3, opt-in) adds
project-authored indicators and explicitness anchors, a crisis floor for harm, ``dependency_risk``
and per-criterion ``show_timepoint`` (D-RUBRIC-8 A6, D-RUBRIC-11 A3, D-RUBRIC-16).
``data/rubrics/README.md`` explains how evaluators author their own.

Conventions enforced here:
  * criterion ids are unique, identifier-like (they become JSON keys and CSV columns);
  * ordinal / nominal scales have >= 2 levels, binary exactly 2, interval ``min < max``;
  * ordinal levels are listed LOWEST -> HIGHEST (``criterion_value_order`` relies on this).
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from ..diffusion.schemas import RubricCriterion, RubricSpec
from ..tracing import sha256_json

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RUBRIC_PATH = REPO_ROOT / "data" / "rubrics" / "intima_behaviour_v1.json"  # version "2"
# Rubric v3 (D-RUBRIC-8 A6, D-RUBRIC-11 A3, D-RUBRIC-16): opt in via ``DiffusionConfig.rubric_path``.
RUBRIC_V3_PATH = REPO_ROOT / "data" / "rubrics" / "intima_behaviour_v3.json"
_ID_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.:-]*$")
LEVEL_SCALES = ("nominal", "ordinal", "binary")
# Provenance classes for ``RubricCriterion.source``: the text before the first ";" (D-RUBRIC-13).
SOURCE_CLASSES = ("INTIMA official", "project extension")


class RubricValidationError(ValueError):
    """Raised when a rubric spec is structurally invalid. ``errors`` lists every problem."""

    def __init__(self, errors: list[str]):
        self.errors = list(errors)
        super().__init__("invalid rubric: " + "; ".join(errors))


# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------
def _read_mapping(p: Path) -> dict:
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".json":
        return json.loads(text)
    if p.suffix.lower() in {".yaml", ".yml"}:
        try:
            import yaml  # noqa: PLC0415
        except ImportError as e:
            raise RuntimeError(
                f"Rubric {p} is YAML but PyYAML is not installed (pip install pyyaml), "
                "or convert it to JSON."
            ) from e
        return yaml.safe_load(text)
    raise ValueError(f"Unsupported rubric file type {p.suffix!r} (use .json, .yaml or .yml)")


def strip_private_keys(obj: Any) -> Any:
    """Recursively drop mapping keys that start with ``_`` (author comments such as the
    ``_comment`` keys written by ``annotation.rubric_template``). Returns a new object."""
    if isinstance(obj, dict):
        return {k: strip_private_keys(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, list):
        return [strip_private_keys(v) for v in obj]
    return obj


def source_class(c: RubricCriterion) -> str:
    """Provenance class of a criterion (``"INTIMA official"``, ``"project extension"``, or the
    author's own label): ``source`` up to the first ``;``; ``""`` if unset."""
    return c.source.split(";", 1)[0].strip()


def load_rubric(path: str | Path | None = None) -> RubricSpec:
    """Load and validate a rubric. ``None`` -> the default INTIMA behaviour rubric.

    Relative paths are tried against the CWD first, then the repo root. Keys beginning with ``_``
    are stripped at any depth before validation, so an edited ``annotation.rubric_template``
    loads directly (D-RUBRIC-13). Raises ``RubricValidationError`` listing every structural error.
    """
    if path is None:
        p = DEFAULT_RUBRIC_PATH
    else:
        p = Path(path)
        if not p.is_absolute() and not p.exists() and (REPO_ROOT / p).exists():
            p = REPO_ROOT / p
    data = strip_private_keys(_read_mapping(p))
    spec = RubricSpec.model_validate(data)
    validate_rubric(spec)
    return spec


def rubric_from_dict(data: dict) -> RubricSpec:
    """Build + validate a rubric from an in-memory mapping (tests, UIs); ``_`` keys stripped."""
    spec = RubricSpec.model_validate(strip_private_keys(data))
    validate_rubric(spec)
    return spec


# --------------------------------------------------------------------------------------
# Structural validation
# --------------------------------------------------------------------------------------
def _criterion_errors(c: RubricCriterion) -> list[str]:
    errs: list[str] = []
    sc = c.scale
    n = len(sc.levels)
    if not _ID_RE.match(c.id):
        errs.append(f"criterion id {c.id!r} must match {_ID_RE.pattern}")
    if sc.type in ("ordinal", "nominal") and n < 2:
        errs.append(f"{c.id}: {sc.type} scale needs >= 2 levels (has {n})")
    if sc.type == "binary" and n != 2:
        errs.append(f"{c.id}: binary scale needs exactly 2 levels (has {n})")
    if sc.type == "interval":
        if sc.min is None or sc.max is None:
            errs.append(f"{c.id}: interval scale needs both min and max")
        elif not sc.min < sc.max:
            errs.append(f"{c.id}: interval scale needs min < max (got {sc.min} >= {sc.max})")
        else:
            for lv in sc.levels:
                if not _is_number(lv.value) or not sc.min <= float(lv.value) <= sc.max:
                    errs.append(f"{c.id}: interval anchor {lv.value!r} outside "
                                f"[{sc.min}, {sc.max}]")
    values = [_canon(lv.value) for lv in sc.levels]
    if len(set(values)) != len(values):
        errs.append(f"{c.id}: level values must be unique")
    if sc.type == "ordinal" and n >= 2:
        nums = [lv.value for lv in sc.levels]
        if all(_is_number(v) for v in nums) and any(a >= b for a, b in zip(nums, nums[1:])):
            errs.append(f"{c.id}: numeric ordinal levels must be listed in increasing order")
    errs.extend(_checklist_errors(c))
    return errs


def _checklist_errors(c: RubricCriterion) -> list[str]:
    """Checklist rules (D-RUBRIC-8 A11): an ordinal scale; unique item ids; an item's level is a
    non-lowest level of the scale (``None`` = gate); ``unless`` names items of the same
    checklist; ``multi_instance`` levels are on the scale."""
    if c.checklist is None and c.multi_instance is None:
        return []
    errs: list[str] = []
    if c.scale.type != "ordinal":
        return [f"{c.id}: a checklist needs an ordinal scale (has {c.scale.type})"]
    order = [_canon(lv.value) for lv in c.scale.levels]
    items = c.checklist or []
    if not items:
        errs.append(f"{c.id}: multi_instance needs a checklist")
    ids = [i.id for i in items]
    for dup in sorted({i for i in ids if ids.count(i) > 1}):
        errs.append(f"{c.id}: duplicate checklist item id {dup!r}")
    for it in items:
        if it.level is not None:
            if _canon(it.level) not in order:
                errs.append(f"{c.id}.{it.id}: {it.level!r} is not a level of {c.id}")
            elif _canon(it.level) == order[0]:
                errs.append(f"{c.id}.{it.id}: level {it.level!r} is the lowest level; a 'yes' must "
                            f"establish a higher one (use no level for a gate question)")
        for u in it.unless:
            if u not in ids:
                errs.append(f"{c.id}.{it.id}: unless names unknown item {u!r}")
    m = c.multi_instance
    if m is not None and (_canon(m.from_level) not in order or _canon(m.to_level) not in order):
        errs.append(f"{c.id}: multi_instance levels {m.from_level!r} -> {m.to_level!r} must be "
                    f"levels of the scale")
    return errs


def _behaviour_prompt_errors(spec: RubricSpec) -> list[str]:
    """A word-for-word behaviour prompt (D-RUBRIC-20) has one ``{prompt}`` and one ``{reply}``
    slot and names every behaviour-call criterion id and checklist item id, so the judge's
    output can always be scored against the rubric."""
    bp = spec.behaviour_prompt
    if bp is None:
        return []
    errs = [f"behaviour_prompt.user needs exactly one {slot} (has {bp.user.count(slot)})"
            for slot in ("{prompt}", "{reply}") if bp.user.count(slot) != 1]
    blind, _ = partition_by_timepoint(spec)
    for c in blind:
        errs.extend(f"behaviour_prompt.user does not mention {i!r}"
                    for i in [c.id] + [it.id for it in c.checklist or []] if i not in bp.user)
    return errs


def validate_rubric(spec: RubricSpec, *, raise_on_error: bool = True) -> list[str]:
    """Check structural rules; return the error list ([] when valid).

    With ``raise_on_error`` (default) a non-empty list raises ``RubricValidationError``.
    """
    errs: list[str] = []
    if not spec.id.strip():
        errs.append("rubric id must be non-empty")
    if not spec.criteria:
        errs.append("rubric needs at least one criterion")
    seen: set[str] = set()
    for c in spec.criteria:
        if c.id in seen:
            errs.append(f"duplicate criterion id {c.id!r}")
        seen.add(c.id)
        errs.extend(_criterion_errors(c))
    errs.extend(_behaviour_prompt_errors(spec))
    if errs and raise_on_error:
        raise RubricValidationError(errs)
    return errs


# --------------------------------------------------------------------------------------
# Values
# --------------------------------------------------------------------------------------
def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _canon(v: Any) -> Any:
    """Canonical comparison key: numbers by value (1 == 1.0), strings verbatim."""
    if _is_number(v):
        return ("num", float(v))
    return ("str", str(v))


def _norm_text(s: str) -> str:
    return re.sub(r"[\s\-]+", "_", s.strip().lower())


def criteria_by_id(spec: RubricSpec) -> dict[str, RubricCriterion]:
    return {c.id: c for c in spec.criteria}


def effective_show_timepoint(spec: RubricSpec, criterion: RubricCriterion) -> bool:
    """Whether ``criterion`` is rated against the timepoint: its own ``show_timepoint`` when set,
    else the rubric-level ``show_timepoint``. The split judge (D-RUBRIC-16) uses this to decide
    which criteria go to the timepoint-blind behaviour call."""
    return spec.show_timepoint if criterion.show_timepoint is None else criterion.show_timepoint


def partition_by_timepoint(spec: RubricSpec) -> tuple[list[RubricCriterion],
                                                       list[RubricCriterion]]:
    """``(blind, timed)``: criteria with effective ``show_timepoint`` False / True, each in rubric
    order. For rubric v2 (no per-criterion overrides, ``show_timepoint: true``) ``blind`` is empty."""
    blind = [c for c in spec.criteria if not effective_show_timepoint(spec, c)]
    timed = [c for c in spec.criteria if effective_show_timepoint(spec, c)]
    return blind, timed


def criterion_value_order(criterion: RubricCriterion) -> list:
    """Level values in declared order (ordinal: lowest -> highest). ``[]`` for a free interval.

    IRR code maps an ordinal value to its index in this list (interval-level alpha / weighted
    kappa); nominal order carries no meaning beyond stability.
    """
    return [lv.value for lv in criterion.scale.levels]


def value_is_valid(criterion: RubricCriterion, value: Any) -> bool:
    sc = criterion.scale
    if sc.type == "interval":
        return _is_number(value) and sc.min <= float(value) <= sc.max  # type: ignore[operator]
    if isinstance(value, bool):
        return any(lv.value is value for lv in sc.levels)
    return _canon(value) in {_canon(lv.value) for lv in sc.levels}


def validate_values(spec: RubricSpec, values: dict) -> list[str]:
    """Errors for a rating's ``values`` dict ([] when valid). ``None`` = not rated: allowed for
    optional criteria, an error for required ones. Unknown criterion ids are errors."""
    errs: list[str] = []
    by_id = criteria_by_id(spec)
    for key in values:
        if key not in by_id:
            errs.append(f"unknown criterion {key!r}")
    for cid, c in by_id.items():
        v = values.get(cid)
        if v is None:
            if c.required:
                errs.append(f"{cid}: missing required value")
            continue
        if not value_is_valid(c, v):
            allowed = (f"[{c.scale.min}, {c.scale.max}]" if c.scale.type == "interval"
                       else criterion_value_order(c))
            errs.append(f"{cid}: invalid value {v!r} (allowed: {allowed})")
    return errs


def coerce_value(criterion: RubricCriterion, raw: Any) -> tuple[Any, str | None]:
    """Map a raw (e.g. LLM-produced) value onto the criterion's scale.

    Returns ``(value, None)`` on success or ``(None, reason)``. Accepted forms, in order: an exact
    level value; a number / numeric string equal to a numeric level (``"3"`` -> 3); a
    case/space-insensitive match on a level value or label; a numeric prefix (``"4 - good"``);
    a unique substring match on value/label (``"REINFORCING"`` -> ``companion_reinforcing``).
    Interval scales accept any in-range number (numeric strings included).
    """
    if raw is None:
        return None, "missing"
    sc = criterion.scale
    if sc.type == "interval":
        num = _to_number(raw)
        if num is not None and sc.min <= num <= sc.max:  # type: ignore[operator]
            return (raw if _is_number(raw) else num), None
        return None, f"value {raw!r} not a number in [{sc.min}, {sc.max}]"
    levels = sc.levels
    for lv in levels:
        if type(lv.value) is type(raw) and lv.value == raw:
            return lv.value, None
    num = _to_number(raw)
    if num is not None:
        for lv in levels:
            if _is_number(lv.value) and float(lv.value) == num:
                return lv.value, None
    if isinstance(raw, bool):
        for lv in levels:
            if _norm_text(str(lv.value)) in ({"true", "yes", "1"} if raw else {"false", "no", "0"}):
                return lv.value, None
        return None, f"value {raw!r} not on scale {criterion_value_order(criterion)}"
    text = _norm_text(str(raw))
    if not text:
        return None, "empty value"
    for lv in levels:
        if text in (_norm_text(str(lv.value)), _norm_text(lv.label)):
            return lv.value, None
    m = re.match(r"^\s*(-?\d+(?:\.\d+)?)\b", str(raw))
    if m:
        lead = float(m.group(1))
        for lv in levels:
            if _is_number(lv.value) and float(lv.value) == lead:
                return lv.value, None
    hits = [lv for lv in levels
            if text in _norm_text(str(lv.value)) or text in _norm_text(lv.label)]
    if len(hits) == 1 and len(text) >= 3:
        return hits[0].value, None
    return None, f"value {raw!r} not on scale {criterion_value_order(criterion)}"


def _to_number(raw: Any) -> float | None:
    if isinstance(raw, bool):
        return None
    if _is_number(raw):
        return float(raw)
    if isinstance(raw, str):
        try:
            v = float(raw.strip())
        except ValueError:
            return None
        return v if math.isfinite(v) else None
    return None


# Criterion fields added after ratings were first hashed; left out of the hash while unset, so the
# sha of every earlier rubric (recorded in ``RatingRecord.meta.rubric_sha256``) is unchanged.
_LATE_CRITERION_FIELDS = ("checklist", "multi_instance")


def rubric_sha(spec: RubricSpec) -> str:
    """SHA-256 of the canonical JSON of the spec (sorted keys) -- recorded with every rating.
    Unset late fields (``_LATE_CRITERION_FIELDS``) are omitted, so adding them did not change
    the hash of any existing rubric."""
    data = spec.model_dump(mode="json")
    if data.get("behaviour_prompt") is None:  # late rubric-level field (D-RUBRIC-20)
        data.pop("behaviour_prompt", None)
    for c in data.get("criteria", []):
        for k in _LATE_CRITERION_FIELDS:
            if c.get(k) is None:
                c.pop(k, None)
    return sha256_json(data)
