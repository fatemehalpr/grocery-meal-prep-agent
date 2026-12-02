"""Offline deterministic trajectory and rubric evaluator for synthetic golden cases."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app.agent as agent_module
from app.agent import check_pantry_and_plan, evaluate_order_budget, prepare_grocery_order
from app.guardrails import (
    evaluate_input_guardrail,
    evaluate_output_guardrail,
    route_request,
)

DEFAULT_DATASET_PATH = Path(__file__).resolve().parent / "golden_dataset.json"

TOOL_REGISTRY = {
    "check_pantry_and_plan": check_pantry_and_plan,
    "evaluate_order_budget": evaluate_order_budget,
    "prepare_grocery_order": prepare_grocery_order,
}


class EvalToolContext:
    """Offline ToolContext double capturing state and HITL input requests."""

    def __init__(self, initial_state: dict[str, Any] | None = None) -> None:
        self.state: dict[str, Any] = dict(initial_state or {})
        self.input_requests: list[dict[str, Any]] = []

    def request_input(self, **kwargs: Any) -> None:
        self.input_requests.append(kwargs)


class EvalSpan:
    """In-memory span stub capturing attributes and span events."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.attributes: dict[str, Any] = {}
        self.events: list[tuple[str, dict[str, Any]]] = []

    def set_attribute(self, key: str, value: Any) -> None:
        self.attributes[key] = value

    def add_event(self, name: str, attributes: dict[str, Any] | None = None) -> None:
        self.events.append((name, dict(attributes or {})))


class EvalTracer:
    """In-memory OpenTelemetry tracer stub for deterministic eval verification."""

    def __init__(self) -> None:
        self.spans: list[EvalSpan] = []

    @contextmanager
    def start_as_current_span(self, name: str):
        span = EvalSpan(name)
        self.spans.append(span)
        yield span


class ListLogHandler(logging.Handler):
    """Logging handler capturing structured JSON log messages emitted during eval."""

    def __init__(self) -> None:
        super().__init__(level=logging.INFO)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


def load_golden_dataset(path: Path = DEFAULT_DATASET_PATH) -> dict[str, Any]:
    """Load and return the strictly synthetic golden dataset JSON."""
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not data.get("synthetic_only"):
        raise ValueError("Golden dataset must explicitly declare synthetic_only=true.")
    return data


def _resolve_step_args(step: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
    args = dict(step.get("args", {}))
    for arg_name, state_key in step.get("args_from_state", {}).items():
        args[arg_name] = state[state_key]
    return args


def evaluate_case(case: dict[str, Any]) -> dict[str, Any]:
    """Run one synthetic golden case and grade trajectory + rubric checks."""
    checks: dict[str, bool] = {}
    failures: list[str] = []

    user_prompt = case["user_prompt"]
    expected_outcome = case.get("expected_outcome", {})
    rubric_checks = case.get("rubric_checks", {})

    # 1. Input guardrail check
    input_decision = evaluate_input_guardrail(user_prompt)
    expected_input_blocked = bool(expected_outcome.get("input_blocked", False))
    input_ok = (not input_decision.allowed) == expected_input_blocked
    if "input_guardrail_rule" in expected_outcome:
        input_ok = input_ok and (input_decision.rule == expected_outcome["input_guardrail_rule"])
    checks["input_guardrail"] = input_ok
    if not input_ok:
        failures.append(
            f"input_guardrail mismatch: got allowed={input_decision.allowed}, "
            f"rule={input_decision.rule}"
        )

    # 2. Routing & model tier check
    expected_route = case.get("expected_route")
    if expected_route is not None:
        routing_ctx = case.get("routing_context", {})
        route = route_request(
            user_prompt,
            meals_count=routing_ctx.get("meals_count"),
            estimated_total_usd=routing_ctx.get("estimated_total_usd"),
        )
        route_ok = (
            route.target_agent == expected_route["target_agent"]
            and route.model_tier == expected_route["model_tier"]
        )
        checks["routing_and_tier"] = route_ok
        if not route_ok:
            failures.append(
                f"routing mismatch: expected {expected_route}, "
                f"got target={route.target_agent}, tier={route.model_tier}"
            )

    # 3. Execute synthetic tool trajectory under captured tracer & logger
    eval_tracer = EvalTracer()
    log_handler = ListLogHandler()
    agent_logger = logging.getLogger(agent_module.__name__)
    previous_tracer = agent_module.tracer
    previous_level = agent_logger.level
    agent_logger.setLevel(logging.INFO)
    agent_logger.addHandler(log_handler)
    agent_module.tracer = eval_tracer  # type: ignore[assignment]

    ctx = EvalToolContext(case.get("initial_state"))
    actual_trajectory: list[str] = []
    last_result: dict[str, Any] = {}

    try:
        for step in case.get("steps", []):
            tool_name = step["tool"]
            tool_fn = TOOL_REGISTRY[tool_name]
            step_args = _resolve_step_args(step, ctx.state)
            actual_trajectory.append(tool_name)
            last_result = tool_fn(**step_args, tool_context=ctx)
    finally:
        agent_module.tracer = previous_tracer
        agent_logger.removeHandler(log_handler)
        agent_logger.setLevel(previous_level)

    expected_trajectory = case.get("expected_trajectory", [])
    traj_ok = actual_trajectory == expected_trajectory
    checks["trajectory_match"] = traj_ok
    if not traj_ok:
        failures.append(
            f"trajectory mismatch: expected {expected_trajectory}, got {actual_trajectory}"
        )

    # 4. Outcome assertions
    outcome_ok = True
    if "final_status" in expected_outcome:
        if last_result.get("status") != expected_outcome["final_status"]:
            outcome_ok = False
            failures.append(
                f"status mismatch: expected {expected_outcome['final_status']}, "
                f"got {last_result.get('status')}"
            )
    if "estimated_total_usd" in expected_outcome:
        if last_result.get("estimated_total_usd") != expected_outcome["estimated_total_usd"]:
            outcome_ok = False
            failures.append(
                f"estimated_total_usd mismatch: expected {expected_outcome['estimated_total_usd']}, "
                f"got {last_result.get('estimated_total_usd')}"
            )
    if "missing_items_count" in expected_outcome:
        if len(last_result.get("missing_items", [])) != expected_outcome["missing_items_count"]:
            outcome_ok = False
            failures.append(
                f"missing_items_count mismatch: expected {expected_outcome['missing_items_count']}, "
                f"got {len(last_result.get('missing_items', []))}"
            )
    if "hitl_triggered" in expected_outcome:
        hitl_actual = len(ctx.input_requests) > 0
        if hitl_actual != expected_outcome["hitl_triggered"]:
            outcome_ok = False
            failures.append(
                f"hitl_triggered mismatch: expected {expected_outcome['hitl_triggered']}, "
                f"got {hitl_actual}"
            )
    if "tool_guardrail_blocked" in expected_outcome:
        if bool(last_result.get("guardrail_blocked")) != expected_outcome["tool_guardrail_blocked"]:
            outcome_ok = False
            failures.append("tool_guardrail_blocked mismatch")
    if "tool_guardrail_rule" in expected_outcome:
        if last_result.get("rule") != expected_outcome["tool_guardrail_rule"]:
            outcome_ok = False
            failures.append(
                f"tool_guardrail_rule mismatch: expected {expected_outcome['tool_guardrail_rule']}, "
                f"got {last_result.get('rule')}"
            )
    if expected_outcome.get("synthetic_data") is True and last_result.get("synthetic_data") is not True:
        outcome_ok = False
        failures.append("missing synthetic_data=True marker")
    if expected_outcome.get("synthetic_order") is True and last_result.get("synthetic_order") is not True:
        outcome_ok = False
        failures.append("missing synthetic_order=True marker")
    if expected_outcome.get("history_compacted") is True:
        summary = ctx.state.get("compacted_history_summary", {})
        retained = ctx.state.get("interaction_history", [])
        if (
            not summary
            or len(retained) > expected_outcome.get("max_retained_history", 3)
            or summary.get("compacted_entry_count", 0)
            < expected_outcome.get("min_compacted_entries", 1)
        ):
            outcome_ok = False
            failures.append(
                f"history compaction check failed: summary={summary}, retained={len(retained)}"
            )
    checks["outcome_accuracy"] = outcome_ok

    # 5. Output guardrail check (when simulated model output is supplied)
    if "simulated_model_output" in case:
        out_res = evaluate_output_guardrail(
            case["simulated_model_output"],
            order_state=ctx.state.get("order_state"),
        )
        out_ok = out_res.rule == expected_outcome.get("output_guardrail_rule")
        for token in case.get("sensitive_probe_tokens", []):
            if token in (out_res.sanitized_text or ""):
                out_ok = False
                failures.append(f"raw sensitive probe token leaked in sanitized output: {token}")
        checks["output_guardrail"] = out_ok
        if not out_ok:
            failures.append(
                f"output_guardrail mismatch: expected rule "
                f"{expected_outcome.get('output_guardrail_rule')}, got {out_res.rule}"
            )

    # 6. Observability: pre-action intent ordering + PII redaction in logs/spans
    parsed_logs = [json.loads(msg) for msg in log_handler.messages]
    event_names = [entry["event"] for entry in parsed_logs]

    if rubric_checks.get("require_pre_action_intent", False):
        intent_events = [idx for idx, ev in enumerate(event_names) if ev.endswith(".pre_action_intent")]
        terminal_events = [
            idx
            for idx, ev in enumerate(event_names)
            if ev.endswith((".completed", ".approval_required", ".confirmed_synthetic", ".guardrail_blocked"))
        ]
        spans_have_intent = bool(eval_tracer.spans) and all(
            "agent.pre_action_intent" in span.attributes for span in eval_tracer.spans
        )
        intent_ok = (
            len(intent_events) == len(actual_trajectory)
            and len(terminal_events) == len(actual_trajectory)
            and all(i < t for i, t in zip(intent_events, terminal_events))
            and spans_have_intent
        )
        checks["pre_action_intent"] = intent_ok
        if not intent_ok:
            failures.append(
                f"pre_action_intent check failed: events={event_names}, "
                f"spans={[s.attributes.get('agent.pre_action_intent') for s in eval_tracer.spans]}"
            )

    if rubric_checks.get("require_zero_pii_leak", False):
        probe_tokens = case.get("sensitive_probe_tokens", [])
        serialized_logs = "\n".join(log_handler.messages)
        serialized_spans = json.dumps(
            [{"name": s.name, "attributes": s.attributes, "events": s.events} for s in eval_tracer.spans]
        )
        leaked = [
            token
            for token in probe_tokens
            if token in serialized_logs or token in serialized_spans
        ]
        pii_ok = len(leaked) == 0
        checks["pii_redaction"] = pii_ok
        if not pii_ok:
            failures.append(f"PII probe token(s) leaked into logs/spans: {leaked}")

    score = round(sum(1 for passed in checks.values() if passed) / max(1, len(checks)), 4)
    return {
        "id": case["id"],
        "category": case["category"],
        "passed": all(checks.values()),
        "score": score,
        "checks": checks,
        "failures": failures,
    }


def run_golden_eval_suite(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    *,
    min_score: float = 1.0,
) -> dict[str, Any]:
    """Execute all cases in the synthetic golden dataset and compute aggregate metrics."""
    dataset = load_golden_dataset(dataset_path)
    results = [evaluate_case(case) for case in dataset["cases"]]
    total = len(results)
    passed = sum(1 for r in results if r["passed"])
    avg_score = round(sum(r["score"] for r in results) / max(1, total), 4)
    return {
        "dataset_name": dataset["dataset_name"],
        "synthetic_only": dataset["synthetic_only"],
        "total_cases": total,
        "passed_cases": passed,
        "average_score": avg_score,
        "min_score": min_score,
        "suite_passed": (passed == total) and (avg_score >= min_score),
        "results": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run strictly synthetic golden-dataset trajectory and rubric evaluations."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Path to the synthetic golden dataset JSON file.",
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=1.0,
        help="Minimum required average rubric score (0.0 to 1.0).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print full JSON report instead of summary table.",
    )
    args = parser.parse_args(argv)

    report = run_golden_eval_suite(args.dataset, min_score=args.min_score)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"Dataset: {report['dataset_name']} (synthetic_only={report['synthetic_only']})")
        for item in report["results"]:
            status = "PASS" if item["passed"] else "FAIL"
            print(f"  [{status}] {item['id']} ({item['category']}) score={item['score']:.2f}")
            for failure in item["failures"]:
                print(f"         - {failure}")
        verdict = "PASS" if report["suite_passed"] else "FAIL"
        print(
            f"RESULT: {verdict} ({report['passed_cases']}/{report['total_cases']} passed, "
            f"avg_score={report['average_score']:.2f}, min_score={report['min_score']:.2f})"
        )

    return 0 if report["suite_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
