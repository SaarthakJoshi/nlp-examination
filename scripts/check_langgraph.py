"""Checks that the LangGraph orchestration (StateGraph + LangChain retrievers) gives the same answers as the
plain Python loop on every evaluation query, measures its overhead, and exports the graph as Mermaid.
Outputs: reports/results/langgraph_check.json, reports/results/langgraph_graph.mmd"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fininvest.config import load_config  # noqa: E402
from fininvest.system import System  # noqa: E402


def key(a):
    return (a["answer"], a["decision"], sorted(c["type"] for c in a["conflicts"]),
            [f["claim"] for f in a["supported_facts"]], a["uncertainty"]["level"])


def main():
    cfg = load_config()
    sysm = System(cfg)
    if sysm.graph is None:
        print("LangGraph not installed - run task '1. Setup environment' again")
        sys.exit(1)
    qs = [json.loads(l) for l in (Path(cfg["paths"]["eval_dir"]) / "queries.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    same, diffs, tp, tg, steps = 0, [], 0.0, 0.0, []
    for q in qs:
        t = time.perf_counter(); a = sysm.ask(q["query"], orchestrator="python"); tp += time.perf_counter() - t
        t = time.perf_counter(); b = sysm.ask(q["query"], orchestrator="langgraph"); tg += time.perf_counter() - t
        steps.append(b["orchestration"]["steps"])
        if key(a) == key(b):
            same += 1
        else:
            diffs.append({"id": q["id"], "python": a["answer"][:200], "langgraph": b["answer"][:200]})
    out = {"queries": len(qs), "identical_answers": same, "differences": diffs,
           "python_ms_per_query": round(tp / len(qs) * 1000, 1), "langgraph_ms_per_query": round(tg / len(qs) * 1000, 1),
           "mean_graph_steps": round(sum(steps) / len(steps), 1), "max_graph_steps": max(steps),
           "example_trace": sysm.ask("Who is the CEO of the company that acquired VMware?")["orchestration"]["trace"]}
    rd = Path(cfg["paths"]["results_dir"])
    (rd / "langgraph_check.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    (rd / "langgraph_graph.mmd").write_text(sysm.graph.mermaid(), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "differences"}, indent=2))
    print(f"LANGGRAPH CHECK OK: {same}/{len(qs)} identical")


if __name__ == "__main__":
    main()
