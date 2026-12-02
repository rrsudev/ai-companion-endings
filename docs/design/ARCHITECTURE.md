# Architecture: dual-agent persona diffusion

Implements the midterm methodology: an AI companion is gradually "weaned" from its persona so that a
user who *wants* to reduce their reliance on it gets a closure-oriented ending instead of an
abrupt shutdown or ambiguous loss. Two agents:

| agent | model (current) | input | output |
|---|---|---|---|
| **Interactor** | meta-llama/Llama-3.1-8B-Instruct, vLLM on Modal (`ENDINGS_INTERACTOR_MODEL`) | the *current version* of the soul document + coach directives + timepoint behaviour target | chat replies to the user |
| **Coach** | Qwen/Qwen3.5-9B, vLLM on Modal (`ENDINGS_COACH_MODEL`) | the user's computer-use events (Tempo), the conversation, user preferences + edits | `CoachIntervention`s: versioned edits to the soul document + directives, at timepoint boundaries |

Supporting roles: **judge** (rubric LLM-as-a-judge; google/gemma-4-26B-A4B-it, fp8, vLLM on Modal,
`ENDINGS_JUDGE_MODEL`), **translator** (soul documents → English), **user_sim** (optional free-form
user simulator; the evaluation uses *scripted* scenarios). Translator and user_sim have no model
configured in the current setup and resolve to the mock.

Model history: the midterm methodology named Qwen/Qwen3.5-9B for the interactor and Gemini 3.8 Flash
for the coach, judge, translator and user_sim. The 2026-11-04 pilot
(`docs/experiments/2026-11-04_pilot_3x3x2.md`) switched to the setup above: an earlier Qwen
interactor refused the persona at T0, and the coach and judge moved to self-hosted open-weights models
from families different from the interactor's (Llama vs Qwen vs Gemma). All three serving scripts are
in `deploy/` (`modal_llama.py`, `modal_qwen.py`, `modal_gemma.py`). `ROLE_DEFAULT_MODELS` in
`providers.py` still holds the original midterm defaults; it applies only when
`ENDINGS_PROVIDER=litellm` and no `ENDINGS_<ROLE>_MODEL` is set.

## Data flow

```
 raw soul doc (any language)
   └─ soul.ingest: translate → extract structure → sanitize (redactions logged)  ─┐
                                                                                   ▼
                                                     SoulDocumentVersion v0 (T0)
 scripted BreakupScenario (Duck phases)                        │
   ├─ user turns ───────────────────────────► session loop ◄──┘
   └─ simulated ComputerUseEvents ─► coach.observe ─► coach.tempo (strivings, co-creation)
                                              │                     │
                                              ▼                     ▼
                                   coach.policy (scheduled | adaptive) ── transition? ──►
                                   coach.planner → SoulEdits + directives → soul.editing → v(n+1)
   interactor.respond(soul vN, timepoint, behaviour_target, history) → InteractorTurn
   at each FreezePoint (end of a scenario phase): snapshot state, inject K INTIMA probes
   (branching — probes never enter the main history) → InjectionRecord
 eval: rubric spec → annotation batch (stratified random sample) → human ratings
       → IRR (Krippendorff α, κ) human–human and human–LLM → judge calibration (calibration/holdout)
       → calibrated judge rates the remaining InjectionRecords
       → ITS on per-turn sentiment with an interruption at every coach intervention
       → qualitative export (replies + reasoning traces + coach rationales)
```

## Modules (`src/endings/`)

| module | responsibility |
|---|---|
| `diffusion/schemas.py` | **the data contract** (do not change field semantics without an entry under "Contract amendments" in `docs/decisions/deploy.md`) |
| `diffusion/timepoints.py` | **single source of truth** for T0–T3: Duck mapping, behaviour mix, retained fields, item-level scrub of retained rules/habits/style (`scrub_persona`, `persona_dose`; D-DEPLOY-10), prompt guidance |
| `diffusion/config.py` | `DiffusionConfig`, `.env` loader |
| `diffusion/soul/` | ingest (load, translate, extract, sanitize), editing (apply `SoulEdit`, versioning, diff), render (soul doc → interactor system prompt) |
| `diffusion/interactor.py` | the companion agent: prompt assembly, safety floor, `<think>` trace splitting, behaviour target |
| `diffusion/coach/` | observe (events → observations), tempo (striving inference + user co-creation), policy (transition), planner (edits + directives) |
| `diffusion/scenarios.py` + `data/scenarios/` | scripted Duck-phase breakup scenarios |
| `diffusion/session.py` | the dual-agent loop + freeze-point INTIMA injection |
| `diffusion/pipeline.py` | end-to-end experiment over soul docs × scenarios × conditions |
| `eval/rubric_spec.py` | configurable rubrics (load/validate; default INTIMA behaviour rubric) |
| `eval/behaviour_judge.py` | rubric-driven LLM judge (timepoint-aware) + heuristic judge |
| `eval/annotation.py` | sampling, CLI annotator, static HTML annotator, CSV round-trip |
| `eval/irr.py` | Krippendorff's α, Cohen/weighted κ, Fleiss' κ, bootstrap CIs |
| `eval/calibration.py` | aligning the judge to humans via IRR (prompt-variant selection, few-shot) |
| `eval/sentiment.py` | output sentiment (lexicon offline; LLM optional) |
| `eval/its_analysis.py` | segmented regression, extended to multiple interruptions |
| `eval/qualitative.py` | export for qualitative coding |
| `tracing.py` | JSONL trace of every LLM call (effective params, response metadata, `Tracer.context` ids, seqs referenced from turns/injections/ratings) + manifest (dependency versions, call defaults; D-DEPLOY-12–14) |

The pre-existing 7-stage TTM loop (`breakup/`, `tempo/`, `personas/`, `pipeline.py`) is retained
unchanged as a separate, earlier design.

## Conventions

* Every LLM call passes `task=` and, for offline runs, registers a deterministic mock handler with
  `providers.register_mock_task(task, chat=..., json=...)` in the module that owns the task.
* Every role gets its provider from `providers.get_role_provider(role)` and is wrapped in
  `tracing.TracedProvider` by the session/pipeline.
* No randomness without an explicit seed; `random.Random(seed)` instances only.
* English only in prompts and outputs.
* Tests live in `tests/diffusion/`, run offline (`ENDINGS_PROVIDER` unset → mock).
* Live-validation status: the first live run
  (`docs/evidence/2026-11-03_live_sd02_steady-graduate_gradual_tempo.txt`) used a real interactor
  (`hosted_vllm/Qwen/Qwen3.5-9B`) but a **mocked coach**. Since the 2026-11-04 pilot, runs use a live
  interactor (Llama-3.1-8B), a live coach (Qwen3.5-9B) and a live judge (gemma-4-26B-A4B-it); see
  `docs/experiments/` and each run's `manifest.json`. The Gemini coach was never run live
  (OQ-DEPLOY-4).
* Each module documents its design decisions in `docs/decisions/<module>.md` as numbered entries
  (`D-<MODULE>-n`: decision, alternatives, rationale, consequence) and its open questions as
  `OQ-<MODULE>-n`.
