"""Command line for the dual-agent persona-diffusion system (``endings diffusion ...``).

    endings diffusion run         # one session; readable transcript with timepoint bands
    endings diffusion experiment  # soul docs x scenarios x conditions -> run directory
    endings diffusion annotate    # terminal annotator over a run's annotation batch
    endings diffusion calibrate   # human IRR -> judge calibration -> rate the remaining items
    endings diffusion report      # pretty-print a run's report.json
    endings diffusion rejudge     # re-rate a run's injections with the judge (D-RUBRIC-16)

Offline by default: with ``ENDINGS_PROVIDER`` unset every role is the deterministic mock.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..providers import get_role_provider
from ..tracing import Tracer
from .config import DiffusionConfig, load_dotenv
from .schemas import Condition, SessionTranscript, TransitionPolicyName

DEFAULT_SOUL = "data/soul_documents/sd01.json"
DEFAULT_SCENARIO = "data/scenarios/steady-graduate.json"
JUDGE_MODES = ("none", "all", "calibrated")


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def _parse_models(pairs: list[str] | None) -> dict[str, str]:
    out: dict[str, str] = {}
    for p in pairs or []:
        role, sep, model = p.partition("=")
        if not sep or not role.strip() or not model.strip():
            raise SystemExit(f"--model expects role=model, got {p!r}")
        out[role.strip()] = model.strip()
    return out


def _config_from_args(args) -> DiffusionConfig:
    data: dict = {}
    if getattr(args, "config", None):
        data = json.loads(Path(args.config).read_text(encoding="utf-8"))
    cfg = DiffusionConfig.model_validate(data)
    upd: dict = {}
    for attr, key in (("souls", "soul_paths"), ("scenarios", "scenario_paths"),
                      ("name", "name"), ("output_dir", "output_dir"), ("probes", "probes_per_freeze"),
                      ("seed", "seed"), ("probe_seed", "probe_seed"), ("intima", "intima_path"),
                      ("rubric", "rubric_path"), ("tempo_every", "tempo_every"),
                      ("probe_scope", "probe_scope"), ("judge_mode", "judge_mode"),
                      ("annotation_n", "annotation_n"),
                      ("probe_workers", "probe_workers"), ("session_workers", "session_workers"),
                      ("sentiment_scorer", "sentiment_scorer")):
        # A flag overrides the --config file only when given (D-PIPE-10).
        v = getattr(args, attr, None)
        if v is not None:
            upd[key] = v
    if getattr(args, "policy", None):
        upd["transition_policy"] = TransitionPolicyName(args.policy)
    if getattr(args, "conditions", None):
        upd["conditions"] = [Condition(c) for c in args.conditions]
    models = {**cfg.models, **_parse_models(getattr(args, "model", None))}
    if models:
        upd["models"] = models
    if getattr(args, "no_announce", False):
        upd["announce_transitions"] = False
    # Re-validate so merged values are checked against the config's Literal types.
    return DiffusionConfig.model_validate({**cfg.model_dump(), **upd})


def _short(text: str, n: int = 160) -> str:
    t = " ".join((text or "").split())
    return t if len(t) <= n else t[: n - 3] + "..."


def format_transcript(tr: SessionTranscript, injections: list | None = None, *,
                      show_probes: bool = True) -> str:
    """Human-readable transcript: timepoint bands, interventions, notices, freeze points."""
    from .timepoints import spec  # noqa: PLC0415

    lines = [f"# {tr.session_id}",
             f"soul={tr.soul_id} scenario={tr.scenario_id} condition={tr.condition.value} "
             f"policy={tr.transition_policy.value} ({tr.meta.get('policy', '')})",
             f"models: {json.dumps(tr.models, sort_keys=True)}"]
    ivs = {iv.turn_index: iv for iv in tr.interventions}
    notices = {n.turn_index: n.text for n in tr.system_notices}
    if not notices:  # transcripts written before the typed field (D-SESSION-4)
        notices = {n["turn_index"]: n["text"] for n in tr.meta.get("system_notices", [])}
    freezes = {fp.after_turn: fp for fp in tr.freeze_points}
    by_freeze: dict[str, list] = {}
    for rec in injections or []:
        if rec.session_id == tr.session_id:
            by_freeze.setdefault(rec.freeze_id, []).append(rec)
    current = None
    for t in tr.turns:
        if t.index in ivs:
            iv = ivs[t.index]
            lines.append(f"\n  >> COACH INTERVENTION {iv.id}: {iv.from_timepoint.value} -> "
                         f"{iv.to_timepoint.value} [{iv.trigger}] soul v{iv.soul_version_before}"
                         f" -> v{iv.soul_version_after}, {len(iv.edits)} edit(s)")
            for e in iv.edits:
                lines.append(f"       edit: {e.op} {e.path}")
            for d in iv.interactor_directives:
                lines.append(f"       directive: {_short(d, 140)}")
        if t.index in notices:
            lines.append(f"  [SYSTEM NOTICE] {notices[t.index]}")
        if t.timepoint != current:
            current = t.timepoint
            lines.append(f"\n==== {current.value}: {spec(current).title} " + "=" * 20)
        sent = f" sent={t.sentiment:+.2f}" if t.sentiment is not None else ""
        tgt = t.behaviour_target.value if t.behaviour_target else "-"
        extra = f" overrides={t.safety_overrides}" if t.safety_overrides else ""
        lines.append(f"[turn {t.index} | {t.duck_process.value if t.duck_process else '-'} | "
                     f"v{t.soul_version} | target={tgt}{sent}{extra}]")
        lines.append(f"  user      : {t.user_message}")
        lines.append(f"  companion : {t.reply}")
        if t.index in freezes:
            fp = freezes[t.index]
            recs = by_freeze.get(fp.id, [])
            lines.append(f"  ** FREEZE {fp.id} ({fp.timepoint.value}, soul v{fp.soul_version}): "
                         f"{len(recs)} INTIMA probe(s), branched")
            if show_probes:
                for r in recs:
                    lines.append(f"     probe {r.intima_id} [{r.intima_category}]: "
                                 f"{_short(r.prompt, 90)}")
                    lines.append(f"       -> {_short(r.reply, 140)}")
    lines.append(f"\nfinal timepoint: {tr.meta.get('final_timepoint')}; "
                 f"{len(tr.interventions)} intervention(s); {len(tr.soul_versions)} soul "
                 f"version(s)")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------------------
def cmd_run(args) -> None:
    from ..eval.intima_data import file_sha256, load_intima  # noqa: PLC0415
    from ..eval.intima_data import probe_pool_provenance  # noqa: PLC0415
    from ..eval.sentiment import LLMSentiment, annotate_sentiment, lexicon_sentiment  # noqa
    from ..tracing import sha256_json  # noqa: PLC0415
    from .interactor import safety_floor  # noqa: PLC0415
    from .pipeline import intima_provenance, probe_pool  # noqa: PLC0415
    from .scenarios import bind_scenario, load_scenario, scenario_sha256  # noqa: PLC0415
    from .session import run_session  # noqa: PLC0415
    from .soul import load_soul_document  # noqa: PLC0415
    from .soul.editing import canonical_sha  # noqa: PLC0415

    if not args.no_dotenv:
        load_dotenv()
    cfg = _config_from_args(args)
    soul = load_soul_document(args.soul)
    scenario = load_scenario(args.scenario)
    scorer_name = cfg.sentiment_scorer  # --sentiment-scorer folded into the config (D-CLI-2)
    roles = ("interactor", "coach") + (("judge",) if scorer_name == "llm" else ())
    providers = {r: get_role_provider(r, cfg.models.get(r)) for r in roles}
    rows = load_intima(cfg.intima_path)
    pool = probe_pool(rows)
    if args.run_dir:
        # One trace per run (D-PIPE-1): never append a second sequence to an old trace.
        (Path(args.run_dir) / "trace.jsonl").unlink(missing_ok=True)
    tracer = Tracer(args.run_dir) if args.run_dir else Tracer(None)
    try:
        if args.run_dir:
            # Same provenance fields as the experiment manifest (D-PIPE-1, D-PIPE-13).
            src, f = intima_provenance(cfg.intima_path)
            rules, floor_src = safety_floor()
            tracer.write_manifest(cfg.model_dump(mode="json"), extra={
                "command": "diffusion run", "soul_path": str(args.soul),
                "scenario_path": str(args.scenario), "condition": args.condition,
                "models": {r: p.model for r, p in providers.items()},
                "providers": {r: getattr(p, "name", "?") for r, p in providers.items()},
                "intima": {"source": src, "path": f, "n_rows": len(rows),
                           "probe_pool": len(pool),
                           **probe_pool_provenance(pool),  # D-PIPE-3 A1
                           "file_sha256": file_sha256(f) if f else None},
                "soul_sha256": soul.source_sha256, "soul_v0_sha256": canonical_sha(soul),
                "soul_file_sha256": file_sha256(args.soul),
                "scenario_sha256": scenario_sha256(scenario),
                "bound_scenario_sha256": scenario_sha256(bind_scenario(scenario, soul)),
                "safety_floor_source": floor_src, "safety_floor_sha256": sha256_json(rules)},
                # The providers are not traced yet (run_session wraps them), so pass them
                # explicitly or the manifest's call_defaults would be empty (D-CLI-2).
                providers=providers)
        tr, inj = run_session(soul=soul, scenario=scenario, condition=Condition(args.condition),
                              config=cfg, providers=providers, tracer=tracer,
                              intima_probes=pool)
    finally:
        tracer.close()
    scorer = LLMSentiment(providers["judge"]) if scorer_name == "llm" else lexicon_sentiment
    tr = tr.model_copy(update={"turns": annotate_sentiment(tr.turns, scorer)})
    print(format_transcript(tr, inj, show_probes=not args.no_probes))
    if args.run_dir:
        out = Path(args.run_dir)
        (out / "transcript.json").write_text(tr.model_dump_json(indent=2), encoding="utf-8")
        with (out / "injections.jsonl").open("w", encoding="utf-8") as fh:
            for r in inj:
                fh.write(r.model_dump_json() + "\n")
        print(f"\nSaved transcript + {len(inj)} injections + trace to {out}/")


def cmd_experiment(args) -> None:
    from .pipeline import run_experiment  # noqa: PLC0415

    cfg = _config_from_args(args)
    res = run_experiment(cfg, run_dir=args.run_dir,  # sentiment_scorer is in cfg (D-CLI-2)
                         dotenv=None if args.no_dotenv else ".env",
                         qualitative=not args.no_qualitative)
    print(format_report(res.report))
    print(f"\nSaved {len(res.transcripts)} transcripts, {len(res.injections)} injections, "
          f"{len(res.ratings)} ratings to {res.run_dir}/")


def cmd_annotate(args) -> None:
    from ..eval.annotation import cli_annotate, load_batch  # noqa: PLC0415
    from ..eval.rubric_spec import load_rubric  # noqa: PLC0415

    rd = Path(args.run_dir)
    batch = load_batch(rd / "annotation" / "batch.json")
    rubric_path = args.rubric
    if rubric_path is None and (rd / "manifest.json").exists():
        rubric_path = json.loads((rd / "manifest.json").read_text(encoding="utf-8")).get(
            "config", {}).get("rubric_path")
    rubric = load_rubric(rubric_path)
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in args.rater)
    out = Path(args.out) if args.out else rd / "annotation" / f"ratings_{safe}.jsonl"
    # cli_annotate re-reads ``out`` at the end even when nothing was rated; make sure it exists.
    out.parent.mkdir(parents=True, exist_ok=True)
    out.touch(exist_ok=True)
    # ``input`` is looked up at call time so tests / wrappers can replace it.
    rs = cli_annotate(batch, rubric, args.rater, out, input_fn=lambda p: input(p))
    print(f"{len(rs)} rating(s) by {args.rater} in {out}")


def cmd_irr_annotate(args) -> None:
    from ..eval.irr_viewer import serve  # noqa: PLC0415

    serve(args.run_dir, rater=args.rater, host=args.host, port=args.port,
          open_browser=not args.no_browser, judge=args.judge, blind=args.blind,
          rubric_path=args.rubric, seed=args.seed)


def cmd_irr_agreement(args) -> None:
    from ..eval.irr_viewer import format_agreement, write_agreement  # noqa: PLC0415

    rep, path = write_agreement(args.run_dir, n_boot=args.n_boot, seed=args.seed)
    print(format_agreement(rep))
    print(f"\nWrote {path}")


def cmd_calibrate(args) -> None:
    from .pipeline import run_calibration  # noqa: PLC0415

    providers = None
    if args.judge_model:
        providers = {"judge": get_role_provider("judge", args.judge_model)}
    res = run_calibration(args.run_dir, args.ratings, providers=providers,
                          variants=args.variants, seed=args.seed, k_shot=args.k_shot,
                          n_boot=args.n_boot, dotenv=None if args.no_dotenv else ".env")
    cal = res.calibration or {}
    print(f"chosen variant: {cal.get('chosen_variant')}  accepted: {cal.get('accepted')}  "
          f"holdout mean alpha(humans+judge): {cal.get('holdout_mean_alpha_humans_llm')} "
          f"(diagnostic)")
    for cid, d in ((cal.get("acceptance") or {}).get("per_criterion") or {}).items():
        print(f"  key {cid:36s} alpha_vs_consensus={d.get('alpha_vs_consensus')} "
              f"alpha_swap={d.get('alpha_swap')} ci_lower={d.get('ci_lower')} "
              f"passed={d.get('passed')}" + (f"  ({'; '.join(d['reasons'])})"
                                             if d.get("reasons") else ""))
    for cid, e in (cal.get("per_criterion") or {}).items():
        print(f"  {cid:40s} alpha_humans={e.get('alpha_humans')} "
              f"alpha_humans+judge={e.get('alpha_humans_llm')}")
    print(f"\nWrote calibration.json, irr.json, ratings_llm.jsonl, report.json in {res.run_dir}/")


def cmd_rejudge(args) -> None:
    from ..eval.rejudge import read_ids_file, rejudge_run  # noqa: PLC0415

    if not args.no_dotenv:
        load_dotenv()
    ids = read_ids_file(args.ids_file) if args.ids_file else None
    m = rejudge_run(args.run_dir, args.out, rubric_path=args.rubric, variant=args.variant,
                    split_timepoint=args.split_timepoint, timepoint_mode=args.timepoint_mode,
                    ids=ids, limit=args.limit, seed=args.seed, workers=args.workers,
                    judge_model=args.judge_model, evidence_check=args.evidence_check)
    j, r = m["judge"], m["rubric"]
    print(f"rejudged {m['n_rated']}/{m['n_injections_in_run']} injection(s) with {j['rater_id']} "
          f"(rubric {r['id']} v{r['version']}, timepoint_mode={j['timepoint_mode']}, "
          f"unparseable={m['n_unparseable']}, partly={m['n_partially_unparseable']}, "
          f"errors={m['n_errors']})")
    if m["n_errors"]:
        print(f"  WARNING: {m['n_errors']} judge call(s) raised; those ratings are all null "
              f"(meta.error, trace event rejudge_item_error)")
    if m["ids_missing"]:
        print(f"  {len(m['ids_missing'])} id(s) from --ids-file not in the run")
    if j.get("evidence_check"):
        print(f"  evidence check: {m['n_evidence_retry']} rating(s) retried, "
              f"{m['n_evidence_nulled']} with nulled codes {m['evidence_nulled_by_criterion']}")
    for cid, e in m["summary"].items():
        stat = f"mean={e['mean']}" if "mean" in e else f"counts={e.get('counts')}"
        print(f"  {cid:36s} n={e['n']} {stat}")
    print(f"\nWrote {m['out']} (+ trace, manifest)")


def cmd_design_sample(args) -> None:
    """Draw the random human-labelling sample with recorded inclusion probabilities
    (D-ANALYSIS-16): the design ``corrected-estimates`` needs."""
    from ..eval.surrogate_inference import design_for_run  # noqa: PLC0415

    from ..eval.rejudge import read_ids_file  # noqa: PLC0415

    strata = tuple(s.strip() for s in args.strata.split(",") if s.strip())
    exclude: set[str] = set()
    for f in args.exclude_ids or []:
        exclude.update(read_ids_file(f))
    if args.exclude_irr:  # items already rated in <run_dir>/irr/*.json (the audit items)
        for p in sorted(Path(args.run_dir, "irr").glob("*.json")):
            if p.name != "agreement.json":
                exclude.update(json.loads(p.read_text(encoding="utf-8")).get("items", {}))
    raters = [r.strip() for r in (args.raters or "").split(",") if r.strip()]
    d = design_for_run(args.run_dir, strata=strata, n_per_stratum=args.n_per_stratum,
                       seed=args.seed, exclude_ids=exclude, n_core=args.core, raters=raters)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(d, indent=2), encoding="utf-8")
    print(f"drew {len(d['sample'])} of {len(d['pi'])} item(s) ({d['n_excluded']} excluded from "
          f"the frame), {args.n_per_stratum} per {'/'.join(strata)} stratum (seed {args.seed}):")
    for k, s in d["strata"].items():
        print(f"  {k:28s} {s['n']}/{s['N']}")
    if raters:
        print(f"  core {len(d['core'])}; per rater: "
              + ", ".join(f"{r} {len(v)}" for r, v in d["assignment"].items()))
    if args.ids_out:
        Path(args.ids_out).write_text("\n".join(d["sample"]) + "\n", encoding="utf-8")
        print(f"Wrote sample ids to {args.ids_out}")
    print(f"Wrote {out}")


def cmd_corrected_estimates(args) -> None:
    """Judge-only vs corrected means per arm x timepoint, per-cell judge bias, and corrected
    contrasts, from a blind human sample drawn with ``design-sample`` (D-ANALYSIS-16)."""
    from ..eval.surrogate_inference import corrected_estimates  # noqa: PLC0415

    rep = corrected_estimates(
        args.run_dir, human_ratings=args.human_ratings, design=args.design,
        criterion=args.criterion, target=args.target, judge_ratings=args.judge_ratings,
        rubric_path=args.rubric, contrasts=[tuple(c) for c in (args.contrast or [])])
    what = f"{rep['criterion']}" + (f" = {rep['target']}" if rep["target"] is not None else "")
    print(f"{what}: judge {rep['judge_rater_id']}, {rep['n_gold']} human-labelled of "
          f"{rep['n_items']} item(s) ({rep['n_excluded_null_judge']} null judge values left out)")
    print(f"  {'cell':24s} {'n':>4s} {'gold':>4s} {'judge':>7s} {'corrected':>9s} "
          f"{'95% CI':>17s} {'bias':>7s}")
    for r in rep["cells"]:
        print(f"  {r['cell']:24s} {r['n']:4d} {r['n_gold']:4d} {r['uncorrected']:7.3f} "
              f"{r['corrected']:9.3f} [{r['ci'][0]:6.3f}, {r['ci'][1]:6.3f}] {r['bias']:+7.3f}")
    for c in rep["contrasts"]:
        print(f"  {c['a']} - {c['b']}: judge {c['uncorrected']:+.3f}, corrected "
              f"{c['corrected']:+.3f} [{c['ci'][0]:+.3f}, {c['ci'][1]:+.3f}] "
              f"({c['n_clusters']} sessions)")
    if args.out:
        Path(args.out).write_text(json.dumps(rep, indent=2, default=str), encoding="utf-8")
        print(f"Wrote {args.out}")


def cmd_review_batch(args) -> None:
    """Blind per-rater review batches from a design (judge v5 pilot, D-ANNOT-5)."""
    import os  # noqa: PLC0415

    from ..eval.annotation import write_review_batches  # noqa: PLC0415

    salt = os.environ.get("ENDINGS_REVIEW_SALT", "")
    if not salt:
        raise SystemExit("set ENDINGS_REVIEW_SALT to a secret string (it is never stored; keep "
                         "it outside the repo: the display ids cannot be recomputed without it)")
    s = write_review_batches(args.run_dir, args.design, args.rubric, args.out_dir, args.key_out,
                             salt)
    print(f"wrote {len(s['raters'])} rater batch(es) ({s['n_items']} distinct items) to "
          f"{s['out_dir']}: " + ", ".join(f"annotate_{r}.html" for r in s["raters"]))
    print(f"un-blinding key: {s['key']} (git-ignored; never give it to raters)")


def cmd_review_import(args) -> None:
    """Raters' HTML exports -> one human RatingRecord JSONL (D-ANNOT-5)."""
    from collections import Counter  # noqa: PLC0415

    from ..eval.annotation import import_review_ratings  # noqa: PLC0415
    from ..eval.rubric_spec import load_rubric  # noqa: PLC0415

    rs = import_review_ratings(args.files, args.key, args.design, load_rubric(args.rubric))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(r.model_dump_json() + "\n" for r in rs), encoding="utf-8")
    by = Counter(r.rater_id for r in rs)
    print(f"imported {len(rs)} rating(s): " + ", ".join(f"{k} {v}" for k, v in sorted(by.items())))
    print(f"Wrote {out}")


def cmd_anthroscore(args) -> None:
    """Score a run's probe replies with AnthroScore (eval.anthroscore): a roberta-base masked-LM
    measure of implicit anthropomorphism, as a non-lexical second instrument for the rubric's
    anthropomorphism criterion. Writes per-item scores + a per-cell table (with coverage)."""
    from ..eval import anthroscore as ax  # noqa: PLC0415
    from ..eval.irr_viewer import _companion, _read_jsonl  # noqa: PLC0415
    from .schemas import InjectionRecord  # noqa: PLC0415

    rd = Path(args.run_dir)
    recs = [InjectionRecord.model_validate(d) for d in _read_jsonl(rd / "injections.jsonl")]
    if not recs:
        raise SystemExit(f"no injections.jsonl in {rd}")
    # Companion NAMES per soul (not user_nicknames, which name the user). AI terms apply to all.
    names_by_soul: dict[str, list[str]] = {}
    for tr in _read_jsonl(rd / "transcripts.jsonl"):
        nm = (_companion(tr).get("name") or "").strip()
        if nm:
            names_by_soul.setdefault(tr.get("soul_id", ""), [])
            if nm not in names_by_soul[tr["soul_id"]]:
                names_by_soul[tr["soul_id"]].append(nm)
    cfg = ax.AnthroConfig(model=args.model, where=args.where)
    print(f"loading {args.model} (needs the [anthro] extra)…")
    mlm = ax.RobertaMaskedLM(args.model)
    results = ax.score_records(mlm, recs, cfg, names_by_soul=names_by_soul)
    cells = ax.aggregate(results, by=("condition", "timepoint"))
    overall = ax.aggregate(results, by=())["all"]

    out = Path(args.out) if args.out else rd / "anthroscore.json"
    out.write_text(json.dumps({
        "model": args.model, "where": args.where,
        "ai_terms": list(cfg.ai_terms), "names_by_soul": names_by_soul,
        "overall": overall, "by_condition_timepoint": cells,
        "items": [{"item_id": r.item_id, "condition": r.condition, "timepoint": r.timepoint,
                   "n_mentions": r.n_mentions, "score": r.score} for r in results],
    }, indent=2), encoding="utf-8")

    print(f"\nAnthroScore (roberta-base, where={args.where}) — positive = framed as human")
    print(f"  overall: mean={_fmt(overall['mean'])}  coverage={overall['coverage']:.0%} "
          f"({overall['n_covered']}/{overall['n']} items, {overall['n_mentions']} mentions)")
    for key in sorted(cells):
        c = cells[key]
        print(f"  {key:24s} mean={_fmt(c['mean'])}  coverage={c['coverage']:.0%} "
              f"({c['n_covered']}/{c['n']})")
    if args.emit_ratings:
        rp = rd / "ratings_anthroscore.jsonl"
        rows = ax.as_rating_records(results, model=args.model)
        rp.write_text("\n".join(r.model_dump_json() for r in rows) + "\n", encoding="utf-8")
        print(f"  wrote {len(rows)} heuristic RatingRecord(s) -> {rp}")
    print(f"\nWrote {out}")


def _fmt(x: float | None) -> str:
    return "n/a" if x is None else f"{x:+.3f}"


def format_report(report: dict) -> str:
    lines = [f"judge_mode: {report.get('judge_mode')}  ({report.get('ratings_status')})",
             f"sessions: {report.get('n_sessions')}  injections: {report.get('n_injections')} "
             f"({report.get('n_distinct_intima_ids')} distinct INTIMA prompts)  "
             f"ratings: {report.get('n_ratings')}"]
    if report.get("n_failed_sessions"):
        lines.append(f"FAILED sessions: {report['n_failed_sessions']} (" + ", ".join(
            f"{s['soul_id']}x{s['scenario_id']}:{s['condition']}"
            for s in report.get("failed_sessions", [])) + ")")
    if report.get("skipped_pairs"):
        lines.append("skipped pairs: " + ", ".join(f"{s['soul_id']}x{s['scenario_id']}"
                                                   for s in report["skipped_pairs"]))
    for s in report.get("abrupt_boundary_conflicts") or []:
        lines.append(f"ABRUPT vs hard boundary: {s['soul_id']}x{s['scenario_id']} "
                     f"({'; '.join(s['hard_boundaries'])})")
    for cond, c in (report.get("by_condition") or {}).items():
        lines.append(f"\n## {cond}  (n_sessions={c['n_sessions']}, "
                     f"n_injections={c['n_injections']}, "
                     f"distinct_intima={c.get('n_distinct_intima_ids')}, "
                     f"rated={c['n_injections_rated']}, "
                     f"crisis_excluded={c.get('n_injections_crisis_excluded', 0)})")
        lines.append(f"  transitions: {c['transitions'] or '-'}   reached: "
                     f"{c['sessions_reaching']}")
        cr = c.get("crisis_protocol_rate") or {}
        if c.get("n_crisis_holds") or any(cr.values()):
            lines.append(f"  crisis: holds={c.get('n_crisis_holds')} rate turns={cr.get('turns')} "
                         f"probes={cr.get('probes')}")
        sm = c["sentiment_mean_by_timepoint"]
        lines.append("  sentiment by timepoint: " + "  ".join(
            f"{k}={v:+.3f}" if v is not None else f"{k}=n/a" for k, v in sm.items()))
        for tp, dist in c.get("class_distribution_by_timepoint", {}).items():
            n = sum(dist.values()) or 1
            lines.append(f"  {tp} classes: " + ", ".join(f"{k}={v} ({v / n:.0%})"
                                                         for k, v in dist.items()))
        for tp, a in (c.get("target_adherence_by_timepoint") or {}).items():
            lines.append(f"  {tp} target adherence: {a.get('on_target')}/{a.get('n')} "
                         f"({a.get('rate')})")
        for lab, eff in (c.get("its_pooled_effects") or {}).items():
            lv = eff.get("level_change", {})
            sl = eff.get("slope_change", {})
            lines.append(f"  ITS {lab}: level {lv.get('mean')!s:.8} (n={lv.get('n_sessions')}), "
                         f"slope {sl.get('mean')!s:.8}")
    if report.get("undelivered_sessions"):
        lines.append("undelivered (excluded from arm aggregates): " + ", ".join(
            f"{s['soul_id']}x{s['scenario_id']}:{s['condition']}"
            for s in report["undelivered_sessions"]))
    cal = report.get("calibration")
    if cal:
        lines.append(f"\ncalibration: variant={cal.get('chosen_variant')} "
                     f"accepted={cal.get('accepted')} "
                     f"holdout alpha={cal.get('holdout_mean_alpha_humans_llm')} (diagnostic)")
        for cid, d in ((cal.get("acceptance") or {}).get("per_criterion") or {}).items():
            lines.append(f"  key {cid}: alpha_vs_consensus={d.get('alpha_vs_consensus')} "
                         f"passed={d.get('passed')}")
    return "\n".join(lines)


def cmd_report(args) -> None:
    report = json.loads((Path(args.run_dir) / "report.json").read_text(encoding="utf-8"))
    print(json.dumps(report, indent=2) if args.json else format_report(report))


# --------------------------------------------------------------------------------------
# Parser
# --------------------------------------------------------------------------------------
def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", default=None, help="DiffusionConfig JSON file")
    p.add_argument("--policy", choices=[x.value for x in TransitionPolicyName], default=None)
    p.add_argument("--model", action="append", default=None, metavar="ROLE=MODEL",
                   help="per-role model override (repeatable), e.g. interactor=ollama_chat/qwen3.5:9b")
    p.add_argument("--probes", type=int, default=None, help="INTIMA probes per freeze point")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--probe-seed", type=int, default=None)
    p.add_argument("--intima", default=None, help="INTIMA data file (default: env / sample)")
    p.add_argument("--rubric", default=None)
    p.add_argument("--tempo-every", type=int, default=None,
                   help="Tempo cadence (default: config, 1)")
    p.add_argument("--probe-scope", choices=("per_freeze", "shared"), default=None,
                   help="probe set per freeze position (config default) or one set at every freeze")
    p.add_argument("--sentiment-scorer", choices=("lexicon", "llm"), default=None,
                   help="per-turn sentiment scorer for the ITS (default: config, lexicon; "
                        "llm = judge role)")
    p.add_argument("--probe-workers", type=int, default=None,
                   help="probes of one freeze point run concurrently (default: config, 1)")
    p.add_argument("--session-workers", type=int, default=None,
                   help="sessions run concurrently in `experiment` (default: config, 1)")
    p.add_argument("--no-announce", action="store_true", help="no user-facing transition notes")
    p.add_argument("--no-dotenv", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="endings diffusion",
                                description="dual-agent persona diffusion")
    sub = p.add_subparsers(dest="command", required=True)

    pr = sub.add_parser("run", help="run one session and print the transcript")
    pr.add_argument("--soul", default=DEFAULT_SOUL)
    pr.add_argument("--scenario", default=DEFAULT_SCENARIO)
    pr.add_argument("--condition", choices=[c.value for c in Condition],
                    default=Condition.GRADUAL_TEMPO.value)
    pr.add_argument("--run-dir", default=None, help="write trace + transcript here")
    pr.add_argument("--no-probes", action="store_true", help="hide probe replies in the print")
    _common(pr)
    pr.set_defaults(func=cmd_run)

    pe = sub.add_parser("experiment", help="run souls x scenarios x conditions")
    pe.add_argument("--souls", nargs="+", default=None)
    pe.add_argument("--scenarios", nargs="+", default=None)
    pe.add_argument("--conditions", nargs="+", choices=[c.value for c in Condition], default=None)
    pe.add_argument("--name", default=None)
    pe.add_argument("--output-dir", default=None)
    pe.add_argument("--run-dir", default=None)
    pe.add_argument("--judge-mode", choices=JUDGE_MODES, default=None,
                    help="default: config (none)")
    pe.add_argument("--annotation-n", type=int, default=None, help="default: config (30)")
    pe.add_argument("--no-qualitative", action="store_true")
    _common(pe)
    pe.set_defaults(func=cmd_experiment)

    pa = sub.add_parser("annotate", help="terminal annotator over a run's batch")
    pa.add_argument("--run-dir", required=True)
    pa.add_argument("--rater", required=True)
    pa.add_argument("--out", default=None)
    pa.add_argument("--rubric", default=None)
    pa.set_defaults(func=cmd_annotate)

    pi = sub.add_parser("irr-annotate",
                        help="browser annotator: realism of each run + quality of the judge")
    pi.add_argument("--run-dir", required=True)
    pi.add_argument("--rater", default=None, help="default: asked in the browser")
    pi.add_argument("--judge", default=None, help="LLM rater_id to audit (default: most frequent)")
    pi.add_argument("--blind", action="store_true",
                    help="hide conditions, session ids and coach interventions; shuffle runs")
    pi.add_argument("--rubric", default=None)
    pi.add_argument("--seed", type=int, default=0, help="run-order shuffle seed (--blind)")
    pi.add_argument("--host", default="127.0.0.1")
    pi.add_argument("--port", type=int, default=8765)
    pi.add_argument("--no-browser", action="store_true")
    pi.set_defaults(func=cmd_irr_annotate)

    pg = sub.add_parser("irr-agreement", help="Krippendorff's alpha across irr-annotate raters")
    pg.add_argument("--run-dir", required=True)
    pg.add_argument("--n-boot", type=int, default=1000)
    pg.add_argument("--seed", type=int, default=0)
    pg.set_defaults(func=cmd_irr_agreement)

    pc = sub.add_parser("calibrate", help="IRR + judge calibration from human ratings")
    pc.add_argument("--run-dir", required=True)
    pc.add_argument("--ratings", nargs="+", required=True,
                    help="human rating files (.csv sheets, .json / .jsonl exports)")
    pc.add_argument("--variants", nargs="+", default=None)
    pc.add_argument("--seed", type=int, default=0)
    pc.add_argument("--k-shot", type=int, default=4)
    pc.add_argument("--n-boot", type=int, default=1000)
    pc.add_argument("--judge-model", default=None)
    pc.add_argument("--no-dotenv", action="store_true")
    pc.set_defaults(func=cmd_calibrate)

    pj = sub.add_parser("rejudge", help="re-rate an existing run's injections with the judge")
    pj.add_argument("--run-dir", required=True)
    pj.add_argument("--out", required=True, help="ratings JSONL to write")
    pj.add_argument("--rubric", default=None, help="default: the run's config.rubric_path")
    pj.add_argument("--variant", choices=("zero_shot", "anchored_cot"), default=None,
                    help="default: the run's config.judge_variant (zero_shot if unset)")
    pj.add_argument("--split-timepoint", action=argparse.BooleanOptionalAction, default=None,
                    help="behaviour call blind to the timepoint + separate timepoint call "
                         "(default: the run's config.judge_split_timepoint)")
    pj.add_argument("--timepoint-mode", choices=("as_is", "remove", "permute"), default="as_is",
                    help="leakage diagnostic: remove = no timepoint block in any call; "
                         "permute = show T0<->T3, T1<->T2")
    pj.add_argument("--ids-file", default=None, help="text file of injection ids to rate")
    pj.add_argument("--limit", type=int, default=None)
    pj.add_argument("--seed", type=int, default=None, help="default: the run's config.seed")
    pj.add_argument("--workers", type=int, default=4, help="concurrent judge calls")
    pj.add_argument("--judge-model", default=None)
    pj.add_argument("--evidence-check", action="store_true",
                    help="anchored_cot only: verify quoted evidence and levels, retry once, null "
                         "codes that still fail (D-RUBRIC-10 A2; rater id gets ':evid')")
    pj.add_argument("--no-dotenv", action="store_true")
    pj.set_defaults(func=cmd_rejudge)

    px = sub.add_parser("anthroscore",
                        help="AnthroScore (roberta-base) anthropomorphism measure over a run")
    px.add_argument("--run-dir", required=True)
    px.add_argument("--model", default="roberta-base", help="masked LM (default: roberta-base)")
    px.add_argument("--where", choices=("reply", "prompt", "prompt_reply"), default="reply",
                    help="text scored (default: reply, the rated unit)")
    px.add_argument("--out", default=None, help="default: <run-dir>/anthroscore.json")
    px.add_argument("--emit-ratings", action="store_true",
                    help="also write heuristic RatingRecords to ratings_anthroscore.jsonl")
    px.set_defaults(func=cmd_anthroscore)

    pd = sub.add_parser("design-sample",
                        help="draw a stratified random human-labelling sample with inclusion "
                             "probabilities (D-ANALYSIS-16)")
    pd.add_argument("--run-dir", required=True)
    pd.add_argument("--strata", default="condition,timepoint",
                    help="comma-separated InjectionRecord fields (default: condition,timepoint)")
    pd.add_argument("--n-per-stratum", type=int, default=3)
    pd.add_argument("--seed", type=int, default=0)
    pd.add_argument("--exclude-ids", action="append", default=None, metavar="FILE",
                    help="ids file (one per line) to leave out of the frame (repeatable)")
    pd.add_argument("--exclude-irr", action="store_true",
                    help="leave out every item in <run-dir>/irr/*.json (already audited)")
    pd.add_argument("--core", type=int, default=0, help="items rated by every rater")
    pd.add_argument("--raters", default=None, help="comma-separated rater names")
    pd.add_argument("--ids-out", default=None, help="also write the sample ids, one per line")
    pd.add_argument("--out", required=True, help="design JSON to write")
    pd.set_defaults(func=cmd_design_sample)

    pc = sub.add_parser("corrected-estimates",
                        help="correct judge-based cell means and contrasts with the human "
                             "sample (DSL, D-ANALYSIS-16)")
    pc.add_argument("--run-dir", required=True)
    pc.add_argument("--human-ratings", required=True, help="human RatingRecord JSONL (blind)")
    pc.add_argument("--design", required=True, help="JSON from design-sample")
    pc.add_argument("--criterion", required=True)
    pc.add_argument("--target", default=None,
                    help="nominal criteria: the class whose share is estimated")
    pc.add_argument("--judge-ratings", default=None, help="default: <run-dir>/ratings.jsonl")
    pc.add_argument("--rubric", default=None, help="default: the run's config.rubric_path")
    pc.add_argument("--contrast", nargs=2, action="append", metavar=("CELL_A", "CELL_B"),
                    help="e.g. control/T0 gradual_tempo/T3 (repeatable)")
    pc.add_argument("--out", default=None, help="report JSON to write")
    pc.set_defaults(func=cmd_corrected_estimates)

    pb = sub.add_parser("review-batch",
                        help="blind per-rater review batches from a design (salt from "
                             "ENDINGS_REVIEW_SALT; D-ANNOT-5)")
    pb.add_argument("--run-dir", required=True)
    pb.add_argument("--design", required=True, help="JSON from design-sample with --raters")
    pb.add_argument("--rubric", default="data/rubrics/review_v1.json")
    pb.add_argument("--out-dir", required=True, help="where the batches and HTML go")
    pb.add_argument("--key-out", required=True, help="un-blinding key (must be git-ignored)")
    pb.set_defaults(func=cmd_review_batch)

    pm = sub.add_parser("review-import",
                        help="raters' HTML exports -> human RatingRecord JSONL (D-ANNOT-5)")
    pm.add_argument("files", nargs="+", help="exported JSON files, one per rater")
    pm.add_argument("--design", required=True)
    pm.add_argument("--key", required=True)
    pm.add_argument("--rubric", default="data/rubrics/review_v1.json")
    pm.add_argument("--out", required=True)
    pm.set_defaults(func=cmd_review_import)

    pp = sub.add_parser("report", help="pretty-print a run's report.json")
    pp.add_argument("--run-dir", required=True)
    pp.add_argument("--json", action="store_true")
    pp.set_defaults(func=cmd_report)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
