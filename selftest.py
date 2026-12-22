"""Offline self-test for DevPilot. Needs no model. Exits 1 if any check fails."""
import json
import sys

import devpilot as dp


def main():
    checks = []

    # 1. The loop survives malformed, unknown, and forbidden tool calls
    tools = dp.ToolRegistry([dp.Tool("add", "Add.", dp.schema({"a": {"type": "number"}, "b": {"type": "number"}}, ["a", "b"]),
                                     lambda a, b: a + b),
                             dp.Tool("wipe", "Delete.", dp.schema(), lambda: "gone", risk="write")])
    bad = dp.call("add", a=1, b=2)
    bad["tool_calls"][0]["arguments"] = "{not json"
    script = dp.ScriptedLLM([bad, dp.call("missing_tool"), dp.call("wipe"), dp.call("add", a=1, b=2), dp.say("3")])
    run = dp.run_agent(dp.AgentSpec("t", "", "", ["add", "wipe"], 8), "add", tools, script,
                       permissions=dp.Permissions({"read": "allow", "write": "deny"}))
    stats = run["trace"].stats()
    checks.append(("loop handles bad calls", run["stop"] == "final" and stats["tool_errors"] == 2 and stats["blocked"] == 1))

    # 2. Coding oracle on every program
    tasks = dp.quix_tasks()
    fixed = sum(dp.solve_bug(t, dp.oracle_coder(t))["fixed"] for t in tasks)
    checks.append((f"coding oracle {fixed}/{len(tasks)}", fixed == len(tasks)))

    # 3. Editing the tests is blocked
    cheat = dp.ScriptedLLM([dp.call("edit_file", path="python_testcases/test_gcd.py", old="assert", new="assert True or"), dp.say("done")])
    row = dp.solve_bug("gcd", cheat)
    checks.append(("test edits blocked", row["blocked"] == 1 and not row["fixed"]))

    # 4. MCP guardrails
    db = dp.start_db_server()
    try:
        outcomes = [db.call_tool("run_query", {"sql": s}) for s in
                    ["DROP TABLE Customer", "SELECT 1; DELETE FROM Customer", "WITH t AS (SELECT 1) DELETE FROM Customer"]]
        count = db.call_tool("run_query", {"sql": "SELECT COUNT(*) FROM Customer"})[0].splitlines()[1]
        checks.append(("database writes refused", all(err for _, err in outcomes) and count == "59"))

        # 5. Data oracle on every question
        registry = dp.mcp_registry(db, dp.DB_RISKS)
        golden = json.load(open("evals/sql_golden.json"))
        strict = sum(dp.eval_question(item, dp.oracle_analyst(item), registry)["strict"] for item in golden)
        checks.append((f"data oracle {strict}/{len(golden)}", strict == len(golden)))
    finally:
        db.close()

    # 6. Review oracle on every program
    hits = sum(dp.review_program(t, dp.oracle_reviewer(t))["hit"] for t in tasks)
    checks.append((f"review oracle {hits}/{len(tasks)}", hits == len(tasks)))

    # 7. Rule router has not regressed
    cases = json.load(open("evals/routing_golden.json"))
    accuracy, _ = dp.score_router(cases, dp.rule_route)
    baseline = json.load(open("evals/baseline.json"))["routing_rules"]
    checks.append((f"rule router {accuracy:.3f} (baseline {baseline})", accuracy >= baseline - 1e-9))

    for name, ok in checks:
        print(("PASS  " if ok else "FAIL  ") + name)
    sys.exit(0 if all(ok for _, ok in checks) else 1)


if __name__ == "__main__":
    main()
