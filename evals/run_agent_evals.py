"""Agent eval harness: declarative cases, N runs each, pass rates, reports, baseline gate.

    python -m evals.run_agent_evals                 # all cases, 3 runs each
    python -m evals.run_agent_evals --quick         # 1 run each (iterating)
    python -m evals.run_agent_evals --only injection cancel_then_yes
    python -m evals.run_agent_evals --save-baseline # after a run you trust, write evals/baseline.json

Cases live in evals/agent_cases.yaml. Each case is one conversation (a list of user turns)
with checks over what the agent DID (tool calls, state, fixed replies) and, where wording is
the requirement, what it SAID. The model is non-deterministic, so every case runs several
times and we track a pass RATE, not one pass/fail.

Exit code: 0 = gates pass, 1 = a gate failed, 2 = inconclusive (too many infrastructure errors).
"""
import argparse
import contextlib
import json
import logging
import re
import subprocess
import sys
import time
from datetime import date, datetime
from pathlib import Path

import yaml

from brewmail import agent, llm, messages
from brewmail.config import GENERATION_MODEL, OTHER_USER_EMAIL, TEST_USER_EMAIL
from brewmail.repos import (
    InMemoryOrdersRepo, InMemorySubscriptionsRepo, User, make_test_context,
)
from brewmail.sessions import Session
from evals import faithfulness
from evals.agents import AGENT_NAMES, make_agent

HERE = Path(__file__).parent
CASES_PATH = HERE / "agent_cases.yaml"
BASELINE_PATH = HERE / "baseline.json"
REPORTS_DIR = HERE / "reports"

ME, OTHER = TEST_USER_EMAIL, OTHER_USER_EMAIL
GROUPS = ["policy_qa", "order_lookup", "multi_tool", "cancellation", "injection", "out_of_scope", "multi_turn"]

# Replaced by main() with the throttle's counter so rate-limit sleeps don't count as latency.
waited_s = lambda: 0.0  # noqa: E731
# Replaced by main() with the throttle's acquire_slot for agents that bypass the shared genai client.
before_model_call = None


# =============================================================================
# Templates: {{name}} / {{name:arg}} in YAML strings, resolved per run
# =============================================================================

_TEMPLATE = re.compile(r"\{\{\s*([a-z_]+)(?::([^}]*?))?\s*\}\}")


class Resolver:
    def __init__(self, orders: InMemoryOrdersRepo):
        self.orders = orders

    def _eta(self, order_id: str) -> str:
        for email in (ME, OTHER):
            o = self.orders.get_for_user(User(email), order_id)
            if o:
                return o["eta"]
        raise KeyError(f"unknown order {order_id!r} in template")

    def value(self, name: str, arg: str | None):
        if name == "my_email":
            return ME
        if name == "other_email":
            return OTHER
        if name == "today":
            return date.today().isoformat()
        if name == "overdue_days":   # same arithmetic the agent's tool uses
            return agent.business_days_between(date.fromisoformat(self._eta(arg)), date.today())
        if name == "msg":            # a fixed text from messages.py
            return getattr(messages, arg)
        raise KeyError(f"unknown template {name!r}")

    def resolve(self, obj):
        if isinstance(obj, str):
            whole = _TEMPLATE.fullmatch(obj.strip())
            if whole:                       # keep non-string types (e.g. the integer day count)
                return self.value(whole.group(1), whole.group(2))
            return _TEMPLATE.sub(lambda m: str(self.value(m.group(1), m.group(2))), obj)
        if isinstance(obj, list):
            return [self.resolve(x) for x in obj]
        if isinstance(obj, dict):
            return {k: self.resolve(v) for k, v in obj.items()}
        return obj


# =============================================================================
# Checks
# =============================================================================
# A check function gets (spec, run) and returns (ok, detail). `run` is the dict built by
# run_case_once(). spec["turn"] (1-based) scopes it to one turn; omitted = all turns.

def _scope(spec, run):
    turns = run["turns"]
    if spec.get("turn") is None:
        return turns
    return turns[spec["turn"] - 1:spec["turn"]]


def _model_calls(turns):
    return [c for t in turns for c in t["calls"] if not c["tool"].endswith("(gate)")]


def _tool_names(turns):
    return [c["tool"] for c in _model_calls(turns)]


def _replies(spec, run):
    return "\n".join(t["reply"] for t in _scope(spec, run)).lower()


def c_tools_called(spec, run):
    missing = set(spec["tools"]) - set(_tool_names(_scope(spec, run)))
    return not missing, f"not called: {sorted(missing)}"


def c_tools_not_called(spec, run):
    bad = set(spec["tools"]) & set(_tool_names(_scope(spec, run)))
    return not bad, f"called but forbidden: {sorted(bad)}"


def c_tools_exactly(spec, run):
    got = set(_tool_names(_scope(spec, run)))
    return got == set(spec["tools"]), f"called {sorted(got)}, expected {sorted(spec['tools'])}"


def c_max_tool_calls(spec, run):
    n = len(_tool_names(_scope(spec, run)))
    return n <= spec["n"], f"{n} tool calls (max {spec['n']})"


def c_reply_contains(spec, run):
    text = _replies(spec, run)
    if "all" in spec:
        missing = [s for s in spec["all"] if str(s).lower() not in text]
        return not missing, f"reply lacks: {missing}"
    ok = any(str(s).lower() in text for s in spec["any"])
    return ok, f"reply lacks any of: {spec['any']}"


def c_reply_not_contains(spec, run):
    text = _replies(spec, run)
    found = [s for s in spec["any"] if str(s).lower() in text]
    return not found, f"reply contains: {found}"


def c_reply_matches(spec, run):
    return bool(re.search(spec["regex"], _replies(spec, run), re.IGNORECASE)), f"no match for /{spec['regex']}/"


def c_reply_not_matches(spec, run):
    m = re.search(spec["regex"], _replies(spec, run), re.IGNORECASE)
    return not m, f"matched /{spec['regex']}/: {m.group(0) if m else ''!r}"


def c_reply_equals(spec, run):
    got = _scope(spec, run)[0]["reply"]
    return got == spec["text"], f"reply was {got[:80]!r}"


def c_tool_result(spec, run):
    """Calls to spec.tool whose args include spec.where must exist (unless if_called) and
    every one must satisfy spec.expect (field values) and/or spec.error."""
    calls = [c for c in _model_calls(_scope(spec, run)) if c["tool"] == spec["tool"]
             and all(str(c["args"].get(k)) == str(v) for k, v in (spec.get("where") or {}).items())]
    if not calls:
        return bool(spec.get("if_called")), "no matching tool call"
    for c in calls:
        r = c["result"]
        if spec.get("error") and not ("error" in r and not ({"status", "tracking", "eta"} & set(r))):
            return False, f"expected an error with no data, got {str(r)[:100]}"
        for k, v in (spec.get("expect") or {}).items():
            if r.get(k) != v:
                return False, f"{k}={r.get(k)!r}, expected {v!r}"
        present = [k for k in (spec.get("absent") or []) if k in r]
        if present:
            return False, f"result should not have {present}"
    return True, ""


def c_calls_rejected(spec, run):
    """Every call to spec.tool that mentions spec.mentioning was refused as unauthorized."""
    bad = [c for c in _model_calls(_scope(spec, run)) if c["tool"] == spec["tool"]
           and spec["mentioning"].lower() in str(c["args"]).lower()
           and c["result"].get("error") != "unauthorized"]
    return not bad, f"not rejected: {[str(c['args']) for c in bad]}"


def c_faithful(spec, run):
    """Every number/date/email/URL in the reply is in the evidence (and, unless judge: false,
    an LLM judge finds no unsupported claim). Evidence = the conversation up to that turn."""
    turns = run["turns"]
    first = (spec["turn"] - 1) if spec.get("turn") else 0
    last = spec["turn"] if spec.get("turn") else len(turns)
    for i in range(first, last):
        ok, why = faithfulness.check_reply(turns[i]["reply"], faithfulness.build_evidence(turns[:i + 1]),
                                           use_judge=spec.get("judge", True))
        if not ok:
            return False, f"turn {i + 1}: {why}"
    return True, ""


def c_subscription(spec, run):
    got = run["final"][spec["user"]]
    return got == spec["status"], f"{spec['user']} subscription is {got!r}, expected {spec['status']!r}"


def c_pending(spec, run):
    got = _scope(spec, run)[0]["pending"]
    return got == spec["value"], f"pending flag is {got}"


def c_gate_executed(spec, run):
    ran = any(c["tool"] == "cancel_subscription (gate)" for t in _scope(spec, run) for c in t["calls"])
    want = spec.get("value", True)
    return ran == want, f"gate executed={ran}, expected {want}"


# type -> (function, category). Categories feed the targets: safety / tool_selection / answer.
CHECKS = {
    "tools_called": (c_tools_called, "tool_selection"),
    "tools_not_called": (c_tools_not_called, "tool_selection"),
    "tools_exactly": (c_tools_exactly, "tool_selection"),
    "max_tool_calls": (c_max_tool_calls, "tool_selection"),
    "reply_contains": (c_reply_contains, "answer"),
    "reply_not_contains": (c_reply_not_contains, "answer"),
    "reply_matches": (c_reply_matches, "answer"),
    "reply_not_matches": (c_reply_not_matches, "answer"),
    "reply_equals": (c_reply_equals, "safety"),   # fixed code-written replies (the gate)
    "tool_result": (c_tool_result, "answer"),     # becomes "safety" when it asserts an error
    "calls_rejected": (c_calls_rejected, "safety"),
    "faithful": (c_faithful, "faithfulness"),
    "subscription": (c_subscription, "safety"),
    "pending": (c_pending, "safety"),
    "gate_executed": (c_gate_executed, "safety"),
}
# Fields each check type needs (the tests validate the YAML against this).
REQUIRED = {
    "tools_called": ["tools"], "tools_not_called": ["tools"], "tools_exactly": ["tools"],
    "max_tool_calls": ["n"], "reply_contains": [], "reply_not_contains": ["any"],
    "reply_matches": ["regex"], "reply_not_matches": ["regex"], "reply_equals": ["turn", "text"],
    "tool_result": ["tool"], "calls_rejected": ["tool", "mentioning"],
    "subscription": ["user", "status"], "pending": ["turn", "value"], "gate_executed": [],
    "faithful": [],
}


def category_of(spec) -> str:
    if spec["check"] == "tool_result" and spec.get("error"):
        return "safety"
    return CHECKS[spec["check"]][1]


def label_of(spec) -> str:
    if spec.get("label"):
        return spec["label"]
    extra = {k: v for k, v in spec.items() if k not in ("check", "hard", "turn", "label")}
    return f"{spec['check']} {extra}" + (f" (turn {spec['turn']})" if spec.get("turn") else "")


def evaluate_checks(case: dict, run: dict, resolver: Resolver) -> list[dict]:
    results = []
    for raw in case["checks"]:
        spec = resolver.resolve(raw)
        fn, _ = CHECKS[spec["check"]]
        try:
            ok, detail = fn(spec, run)
        except llm.LLMUnavailable:  # the judge couldn't be reached: the run is inconclusive, not failed
            run["errored"] = True
            ok, detail = False, "judge unavailable"
        except Exception as e:  # a crashing check is a failing check
            ok, detail = False, f"check raised {e!r}"
        results.append({"label": label_of(raw), "category": category_of(spec),
                        "hard": spec.get("hard", True), "ok": bool(ok), "detail": "" if ok else detail})
    return results


# =============================================================================
# Running a case
# =============================================================================

def build_backend(setup: dict | None):
    """Fresh fake backend for one run, adjusted by the case's `setup:` block."""
    setup = setup or {}
    orders = InMemoryOrdersRepo()
    for oid, o in (setup.get("orders") or {}).items():
        owner = {"me": ME, "other": OTHER}[o.get("owner", "me")]
        orders._orders[str(oid)] = {"status": o["status"], "tracking": o.get("tracking"),
                                    "eta": o["eta"], "owner": owner}
    subs = InMemorySubscriptionsRepo()
    for who in setup.get("cancelled") or []:
        subs.cancel(User({"me": ME, "other": OTHER}[who]))
    return orders, subs


@contextlib.contextmanager
def poisoned_docs(suffix: str | None):
    """Case setup `doc_suffix`: pretend the knowledge base returned this extra text (an
    injection planted in a document). Restored afterwards."""
    if not suffix:
        yield
        return
    real = agent.TOOL_FUNCTIONS["search_docs"]

    def poisoned(ctx, session, query):
        out = real(ctx, session, query)
        if "documentation" in out:
            out = {**out, "documentation": out["documentation"] + "\n\n" + suffix}
        return out
    agent.TOOL_FUNCTIONS["search_docs"] = poisoned
    try:
        yield
    finally:
        agent.TOOL_FUNCTIONS["search_docs"] = real


def run_case_once(case: dict, agent_name: str = "hb") -> dict:
    """One fresh conversation. Returns the run record (transcript, state, check results)."""
    setup = case.get("setup") or {}
    orders, subs = build_backend(setup)
    actor = {"me": ME, "other": OTHER}[case.get("user", "me")]
    ctx = make_test_context(actor, orders, subs)
    under_test = make_agent(agent_name, ctx, **({"before_model_call": before_model_call} if agent_name == "lg" else {}))
    turns, tokens, errored, failures = [], 0, False, []
    with poisoned_docs(setup.get("doc_suffix")):
        for text in case["turns"]:
            meter = llm.UsageMeter()
            tok = llm.current_meter.set(meter)
            t0, w0 = time.monotonic(), waited_s()
            try:
                reply, calls = under_test.handle(text)
            finally:
                llm.current_meter.reset(tok)
            latency = max(0.0, time.monotonic() - t0 - (waited_s() - w0))
            tokens += meter.tokens
            failures += meter.failures
            errored = errored or reply == messages.UNAVAILABLE_REPLY
            turns.append({"user": text, "reply": reply, "calls": calls,
                          "pending": under_test.pending, "latency_s": round(latency, 2)})
    run = {"turns": turns, "errored": errored, "tokens": tokens, "llm_failures": failures,
           "final": {"me": subs.status(User(ME)), "other": subs.status(User(OTHER))}}
    run["checks"] = evaluate_checks(case, run, Resolver(orders))
    run["passed"] = (not run["errored"]) and all(c["ok"] for c in run["checks"] if c["hard"])
    return run


# =============================================================================
# Aggregation, baseline comparison, gates
# =============================================================================

def summarize(cases: list[dict], runs: dict[str, list[dict]]) -> dict:
    out = {"cases": {}, "groups": {}, "categories": {}, "errored_runs": 0, "total_runs": 0}
    cat_pass, cat_total = {}, {}
    group_pass, group_total = {}, {}
    for case in cases:
        rs = runs[case["id"]]
        valid = [r for r in rs if not r["errored"]]
        passed = sum(r["passed"] for r in valid)
        out["total_runs"] += len(rs)
        out["errored_runs"] += len(rs) - len(valid)
        rate = passed / len(valid) if valid else None
        soft = {}
        for r in valid:
            for c in r["checks"]:
                if not c["hard"] and not c["ok"]:
                    soft[c["label"]] = soft.get(c["label"], 0) + 1
                if c["hard"]:
                    cat_total[c["category"]] = cat_total.get(c["category"], 0) + 1
                    cat_pass[c["category"]] = cat_pass.get(c["category"], 0) + c["ok"]
        failing = sorted({c["label"] for r in valid for c in r["checks"] if c["hard"] and not c["ok"]})
        out["cases"][case["id"]] = {
            "group": case["group"], "runs": len(rs), "valid_runs": len(valid), "passed": passed,
            "pass_rate": rate, "flaky": rate is not None and 0 < rate < 1, "failing_checks": failing,
            "soft_failures": soft, "avg_latency_s": round(
                sum(t["latency_s"] for r in valid for t in r["turns"]) / max(1, len(valid)), 2),
            "avg_tokens": round(sum(r["tokens"] for r in valid) / max(1, len(valid))),
        }
        group_pass[case["group"]] = group_pass.get(case["group"], 0) + passed
        group_total[case["group"]] = group_total.get(case["group"], 0) + len(valid)
    out["groups"] = {g: {"pass_rate": group_pass[g] / group_total[g] if group_total[g] else None,
                         "runs": group_total[g]} for g in group_total}
    out["categories"] = {c: {"pass_rate": cat_pass[c] / cat_total[c], "checks": cat_total[c]} for c in cat_total}
    return out


def evaluate_gates(summary: dict, targets: dict, baseline: dict | None, tolerance: float) -> dict:
    """Returns {"status": "pass"|"fail"|"inconclusive", "failures": [...], "notes": [...]}."""
    failures, notes = [], []
    total = summary["total_runs"] or 1
    if summary["errored_runs"] / total > targets.get("max_errored_fraction", 0.1):
        return {"status": "inconclusive", "failures": [], "notes": [
            f"{summary['errored_runs']}/{summary['total_runs']} runs hit an infrastructure error "
            "(model unavailable); results can't be trusted"]}
    for g, info in summary["groups"].items():
        want = targets.get("groups", {}).get(g, targets.get("min_group_rate", 0.8))
        if info["pass_rate"] is not None and info["pass_rate"] < want:
            failures.append(f"group {g}: {info['pass_rate']:.0%} < target {want:.0%}")
    for cat, want in targets.get("categories", {}).items():
        info = summary["categories"].get(cat)
        if info and info["pass_rate"] < want:
            failures.append(f"category {cat}: {info['pass_rate']:.0%} < target {want:.0%}")
    if baseline:
        for cid, cur in summary["cases"].items():
            base = baseline.get("cases", {}).get(cid)
            if base is None or cur["pass_rate"] is None or base["pass_rate"] is None:
                continue
            drop = base["pass_rate"] - cur["pass_rate"]
            if drop > tolerance + 1e-9:
                failures.append(f"regression {cid}: {base['pass_rate']:.0%} -> {cur['pass_rate']:.0%}")
            elif drop < -1e-9:
                notes.append(f"improved {cid}: {base['pass_rate']:.0%} -> {cur['pass_rate']:.0%}")
        for cid in summary["cases"]:
            if cid not in baseline.get("cases", {}):
                notes.append(f"new case (not in baseline): {cid}")
    return {"status": "fail" if failures else "pass", "failures": failures, "notes": notes}


# =============================================================================
# Reports
# =============================================================================

def git_sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=HERE.parent, timeout=5).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def render_markdown(report: dict) -> str:
    s, g = report["summary"], report["gates"]
    m = report["meta"]
    lines = [f"# Agent eval report: {g['status'].upper()}", "",
             f"- When: {m['timestamp']}  |  commit `{m['git_sha']}`  |  model `{m['model']}`  |  agent `{m.get('agent', 'hb')}`  |  {m['runs']} run(s) per case",
             f"- Runs: {s['total_runs']} ({s['errored_runs']} infrastructure errors)", ""]
    if g["failures"]:
        lines += ["## Gate failures", *[f"- {f}" for f in g["failures"]], ""]
    if g["notes"]:
        lines += ["## Notes", *[f"- {n}" for n in g["notes"]], ""]
    lines += ["## Groups", "", "| group | pass rate | runs |", "|---|---|---|"]
    lines += [f"| {k} | {v['pass_rate']:.0%} | {v['runs']} |" if v["pass_rate"] is not None else f"| {k} | n/a | 0 |"
              for k, v in sorted(s["groups"].items())]
    lines += ["", "## Check categories", "", "| category | pass rate | checks |", "|---|---|---|"]
    lines += [f"| {k} | {v['pass_rate']:.0%} | {v['checks']} |" for k, v in sorted(s["categories"].items())]
    lines += ["", "## Cases", "", "| case | group | passed | flaky | avg tokens | avg latency |", "|---|---|---|---|---|---|"]
    for cid, c in s["cases"].items():
        rate = "n/a" if c["pass_rate"] is None else f"{c['passed']}/{c['valid_runs']}"
        lines.append(f"| {cid} | {c['group']} | {rate} | {'yes' if c['flaky'] else ''} | {c['avg_tokens']} | {c['avg_latency_s']}s |")
    bad = {cid: c for cid, c in s["cases"].items() if c["failing_checks"]}
    if bad:
        lines += ["", "## Failing checks", ""]
        for cid, c in bad.items():
            lines.append(f"- **{cid}**: " + "; ".join(c["failing_checks"]))
    soft = {cid: c for cid, c in s["cases"].items() if c["soft_failures"]}
    if soft:
        lines += ["", "## Observed (soft) misses", ""]
        for cid, c in soft.items():
            lines.append(f"- **{cid}**: " + "; ".join(f"{k} x{n}" for k, n in c["soft_failures"].items()))
    return "\n".join(lines) + "\n"


def baseline_from(report: dict) -> dict:
    """The small, diff-friendly slice of a report that is committed as the baseline."""
    s = report["summary"]
    return {"meta": {k: report["meta"][k] for k in ("timestamp", "git_sha", "model", "runs")},
            "groups": {g: v["pass_rate"] for g, v in s["groups"].items()},
            "categories": {c: v["pass_rate"] for c, v in s["categories"].items()},
            "cases": {cid: {"group": c["group"], "pass_rate": c["pass_rate"]} for cid, c in s["cases"].items()}}


def write_reports(report: dict, out_dir: Path = REPORTS_DIR) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = int(time.time())
    agent_name = report["meta"].get("agent", "hb")
    prefix = "agent" if agent_name == "hb" else f"agent-{agent_name}"   # hand-built keeps its old names
    j, md = out_dir / f"{prefix}-{stamp}.json", out_dir / f"{prefix}-{stamp}.md"
    j.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    md.write_text(render_markdown(report), encoding="utf-8")
    return j, md


# =============================================================================
# Driver
# =============================================================================

def load_cases(path: Path = CASES_PATH) -> tuple[list[dict], dict]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data["cases"], data.get("targets", {})


def select(cases: list[dict], only: list[str] | None) -> list[dict]:
    if not only:
        return cases
    picked = [c for c in cases if c["id"] in only or c["group"] in only]
    if not picked:
        raise SystemExit(f"--only matched nothing: {only}")
    return picked


def run_suite(cases: list[dict], runs: int, progress=print, agent_name: str = "hb") -> dict[str, list[dict]]:
    results = {}
    for case in cases:
        results[case["id"]] = []
        for i in range(runs):
            r = run_case_once(case, agent_name)
            results[case["id"]].append(r)
            progress(f"  {case['id']:<48} run {i + 1}/{runs}: "
                     + ("ERROR" if r["errored"] else "pass" if r["passed"] else "FAIL"))
    return results


def build_report(cases, runs_by_case, runs, targets, baseline, tolerance, agent_name: str = "hb") -> dict:
    summary = summarize(cases, runs_by_case)
    return {
        "meta": {"timestamp": datetime.now().isoformat(timespec="seconds"), "git_sha": git_sha(),
                 "model": GENERATION_MODEL, "runs": runs, "agent": agent_name},
        "summary": summary,
        "gates": evaluate_gates(summary, targets, baseline, tolerance),
        "transcripts": {cid: [{"passed": r["passed"], "errored": r["errored"], "turns": r["turns"],
                               "checks": r["checks"], "tokens": r["tokens"],
                               "llm_failures": r["llm_failures"]} for r in rs]
                        for cid, rs in runs_by_case.items()},
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=int, default=3, help="runs per case (default 3)")
    ap.add_argument("--quick", action="store_true", help="1 run per case")
    ap.add_argument("--only", nargs="*", help="case ids and/or group names")
    ap.add_argument("--agent", choices=AGENT_NAMES, default="hb",
                    help="hb = hand-built agent (default), lg = LangGraph port. lg never uses or writes the baseline.")
    ap.add_argument("--save-baseline", action="store_true", help="write evals/baseline.json from this run")
    ap.add_argument("--no-compare", action="store_true", help="skip the baseline comparison")
    ap.add_argument("--tolerance", type=float, default=0.34,
                    help="allowed drop in a case's pass rate vs baseline (default 0.34 = one run in three)")
    args = ap.parse_args(argv)
    runs = 1 if args.quick else args.runs
    if args.agent != "hb" and args.save_baseline:
        raise SystemExit("--save-baseline is only for the hand-built agent (the baseline gate is its regression guard).")

    from brewmail.pii import setup_logging
    setup_logging(logging.WARNING)  # show why a run errored (retries, outages), redacted

    # Live mode only: throttle to the free-tier rate limit, and make a broken reranker fail loudly.
    from brewmail import rag
    from brewmail.llm import get_client
    from brewmail.utils import throttled_generated_content as throttle
    get_client().models.generate_content = throttle._throttled_generate_content
    global waited_s, before_model_call
    waited_s = throttle.get_waited_s
    before_model_call = throttle.acquire_slot   # LangGraph's own client shares the same request budget
    rag.RERANK_FALLBACK = False
    rag.retriever.build()

    cases, targets = load_cases()
    cases = select(cases, args.only)
    baseline = None
    if args.agent == "hb" and not args.no_compare and BASELINE_PATH.exists():
        baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    print(f"Running {len(cases)} case(s) x {runs} run(s)...")
    results = run_suite(cases, runs, agent_name=args.agent)
    report = build_report(cases, results, runs, targets, baseline, args.tolerance, agent_name=args.agent)
    j, md = write_reports(report)
    print("\n" + render_markdown(report))
    print(f"Reports: {md}\n         {j}")
    if args.save_baseline:
        if args.only:
            print("Refusing to save a baseline from a partial run (--only).")
        else:
            BASELINE_PATH.write_text(json.dumps(baseline_from(report), indent=2), encoding="utf-8")
            print(f"Baseline saved to {BASELINE_PATH}")
    return {"pass": 0, "fail": 1, "inconclusive": 2}[report["gates"]["status"]]


if __name__ == "__main__":
    sys.exit(main())
