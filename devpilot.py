"""DevPilot: agent harness and agents. Generated from AgentHarness.ipynb (cells marked "# export"). Do not edit by hand."""

# export: imports
import os, re, sys, json, time, shutil, hashlib, sqlite3, difflib, tempfile, subprocess
import urllib.request, urllib.error
from collections import Counter
from typing import Optional, List, Dict, Any, Callable

# export: llm
CACHE_DIR = "llm_cache"
_last_call_time = [0.0]

class LLMError(Exception):
    pass

def llm_config():
    """Read provider settings from the environment. Returns None if no model or key is set."""
    key, model = os.environ.get("LLM_API_KEY"), os.environ.get("LLM_MODEL")
    if not key or not model:
        return None
    return {"key": key, "model": model,
            "base": os.environ.get("LLM_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/"),
            "rpm": float(os.environ.get("LLM_RPM", "25"))}

def _cache_path(model, messages, tools):
    blob = json.dumps({"model": model, "messages": messages, "tools": tools}, sort_keys=True)
    return os.path.join(CACHE_DIR, hashlib.sha256(blob.encode()).hexdigest()[:32] + ".json")

def _as_json_text(arguments):
    """Providers send tool arguments as a JSON string. A few send an object. Normalize to a string."""
    if arguments is None or arguments == "":
        return "{}"
    return arguments if isinstance(arguments, str) else json.dumps(arguments)

def llm_call(messages, tools=None, max_tokens=None, timeout=90):
    """One chat completions call. Returns {"content", "tool_calls": [{"id","name","arguments"}], "usage", "cached"}."""
    cfg = llm_config()
    model = cfg["model"] if cfg else os.environ.get("LLM_MODEL", "")
    path = _cache_path(model, messages, tools)
    if os.environ.get("LLM_CACHE", "on") == "on" and os.path.exists(path):
        with open(path) as f:
            reply = json.load(f)
        reply["cached"] = True
        return reply
    if cfg is None:
        raise LLMError("No LLM configured (set LLM_API_KEY and LLM_MODEL) and no cached reply for this request.")

    body = {"model": model, "messages": messages, "temperature": 0,
            "max_tokens": max_tokens or int(os.environ.get("LLM_MAX_TOKENS") or 4096)}
    if tools:
        body["tools"], body["tool_choice"] = tools, "auto"
    if os.environ.get("LLM_EXTRA"):
        body.update(json.loads(os.environ["LLM_EXTRA"]))          # provider-specific fields, e.g. reasoning effort
    data = None
    for attempt in range(6):
        wait = 60.0 / cfg["rpm"] - (time.time() - _last_call_time[0])     # rate limiter
        if wait > 0:
            time.sleep(wait)
        _last_call_time[0] = time.time()
        req = urllib.request.Request(cfg["base"] + "/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", "User-Agent": "devpilot/0.1",
                                              "Authorization": "Bearer " + cfg["key"]})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read())
            break
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:500]
            if e.code in (429, 500, 502, 503, 529) and attempt < 5:
                retry_after = e.headers.get("Retry-After") if e.headers else None
                try:
                    pause = float(retry_after)
                except (TypeError, ValueError):
                    pause = 2.0 * (2 ** attempt)
                time.sleep(min(pause, 60))
                continue
            raise LLMError(f"HTTP {e.code}: {detail}")
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt < 5:
                time.sleep(2.0 * (2 ** attempt))
                continue
            raise LLMError(f"network error: {e}")
    if data is None:
        raise LLMError("no response after retries")

    msg = data["choices"][0]["message"]
    usage = data.get("usage") or {}
    reply = {"content": msg.get("content") or "",
             "tool_calls": [{"id": c.get("id") or f"call_{i}", "name": c["function"]["name"],
                             "arguments": _as_json_text(c["function"].get("arguments"))}
                            for i, c in enumerate(msg.get("tool_calls") or [])],
             "usage": {"prompt_tokens": usage.get("prompt_tokens", 0),
                       "completion_tokens": usage.get("completion_tokens", 0)},
             "cached": False}
    os.makedirs(CACHE_DIR, exist_ok=True)
    with open(path, "w") as f:
        json.dump(reply, f)
    return reply

def llm_ready():
    return llm_config() is not None

# export: scripted
_call_counter = [0]

def say(text):
    """A reply with plain text and no tool call: the model is finished."""
    return {"content": text, "tool_calls": [], "usage": {"prompt_tokens": 0, "completion_tokens": 0}, "cached": False}

def call(name, **arguments):
    """A reply that asks for one tool call."""
    _call_counter[0] += 1
    return {"content": "", "usage": {"prompt_tokens": 0, "completion_tokens": 0}, "cached": False,
            "tool_calls": [{"id": f"call_{_call_counter[0]}", "name": name, "arguments": json.dumps(arguments)}]}

class ScriptedLLM:
    """Stands in for a model. `script` is a list of replies, or a function (messages, tools) -> reply."""
    def __init__(self, script):
        self.script, self.i = script, 0

    def __call__(self, messages, tools=None):
        if callable(self.script):
            return self.script(messages, tools)
        reply = self.script[min(self.i, len(self.script) - 1)]
        self.i += 1
        return reply

# export: tools
def schema(properties=None, required=None):
    """Shorthand for a JSON Schema object describing a tool's arguments."""
    return {"type": "object", "properties": properties or {}, "required": required or []}

class Tool:
    def __init__(self, name, description, parameters, fn, risk="read", terminal=False):
        self.name, self.description, self.parameters = name, description, parameters
        self.fn, self.risk, self.terminal = fn, risk, terminal

    def as_schema(self):
        return {"type": "function", "function": {"name": self.name, "description": self.description,
                                                 "parameters": self.parameters}}

class ToolRegistry:
    def __init__(self, tools=None):
        self.tools = {}
        for t in tools or []:
            self.add(t)

    def add(self, tool):
        self.tools[tool.name] = tool
        return tool

    def get(self, name):
        return self.tools.get(name)

    def schemas(self, names):
        return [self.tools[n].as_schema() for n in names if n in self.tools]

# export: permissions
class Permissions:
    def __init__(self, policy=None, validators=None, approver=None):
        self.policy = policy or {"read": "allow", "write": "ask", "execute": "ask"}
        self.validators = validators or []
        self.approver = approver or (lambda tool, args: False)     # default: nobody approves

    def check(self, tool, args):
        """Returns (allowed, reason)."""
        for validate in self.validators:
            reason = validate(tool, args)
            if reason:
                return False, reason
        decision = self.policy.get(tool.name, self.policy.get(tool.risk, "ask"))
        if decision == "allow":
            return True, ""
        if decision == "deny":
            return False, f"tool '{tool.name}' is not permitted in this session"
        if self.approver(tool, args):
            return True, ""
        return False, f"tool '{tool.name}' needs approval and it was not given"

ALLOW_ALL = {"read": "allow", "write": "allow", "execute": "allow"}

# export: context
def estimate_tokens(messages):
    return sum(len(json.dumps(m)) for m in messages) // 4

def clip(text, limit=3000):
    """Keep the head and tail of a long string."""
    text = str(text)
    if len(text) <= limit:
        return text
    half = limit // 2
    return text[:half] + f"\n... [{len(text) - limit} characters removed] ...\n" + text[-half:]

def compact(messages, budget_tokens=6000, keep_last=6):
    """If the conversation is over budget, stub out old tool results. Returns (messages, number stubbed)."""
    if estimate_tokens(messages) <= budget_tokens:
        return messages, 0
    out, stubbed = [], 0
    cutoff = len(messages) - keep_last
    for i, m in enumerate(messages):
        if i < cutoff and m.get("role") == "tool" and len(m.get("content", "")) > 120:
            m = dict(m, content=f"[earlier tool output removed to save context: {len(m['content'])} characters]")
            stubbed += 1
        out.append(m)
    return out, stubbed

# export: tracing
class Trace:
    def __init__(self, agent="", task_id=""):
        self.agent, self.task_id = agent, task_id
        self.t0, self.events = time.time(), []

    def add(self, kind, **data):
        self.events.append(dict(kind=kind, t_ms=round((time.time() - self.t0) * 1000), **data))

    def stats(self):
        llm = [e for e in self.events if e["kind"] == "llm"]
        return {"llm_calls": len(llm),
                "tool_calls": sum(e["kind"] == "tool" for e in self.events),
                "blocked": sum(e["kind"] == "tool" and e.get("status") == "blocked" for e in self.events),
                "tool_errors": sum(e["kind"] == "tool" and e.get("status") == "error" for e in self.events),
                "prompt_tokens": sum(e.get("prompt_tokens", 0) for e in llm),
                "completion_tokens": sum(e.get("completion_tokens", 0) for e in llm),
                "cached_calls": sum(bool(e.get("cached")) for e in llm),
                "seconds": round(time.time() - self.t0, 2)}

    def save(self, folder="traces"):
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, f"{self.agent}_{self.task_id}.jsonl".replace("/", "_"))
        with open(path, "w") as f:
            for e in self.events:
                f.write(json.dumps(e) + "\n")
        return path

def print_trace(trace, width=110):
    for e in trace.events:
        if e["kind"] == "llm":
            asked = ", ".join(e.get("asked", [])) or "(final answer)"
            note = " [cached]" if e.get("cached") else ""
            print(f"step {e['step']:>2} | MODEL{note} -> {asked}")
            if e.get("text"):
                print(f"        | says: {e['text'][:width]}")
        elif e["kind"] == "tool":
            args = json.dumps(e.get("args", {}))[:70]
            first = (e.get("result", "").strip().splitlines() or [""])[0][:width - 40]
            print(f"        | TOOL {e['tool']}({args}) [{e['status']}] {first}")
        elif e["kind"] == "context":
            print(f"        | CONTEXT compacted: {e['stubbed']} old tool results stubbed")

# export: loop
class AgentSpec:
    def __init__(self, name, description, system_prompt, tool_names, max_steps=12):
        self.name, self.description = name, description
        self.system_prompt, self.tool_names, self.max_steps = system_prompt, list(tool_names), max_steps

def _assistant_message(reply):
    msg = {"role": "assistant", "content": reply["content"] or (None if reply["tool_calls"] else "")}
    if reply["tool_calls"]:
        msg["tool_calls"] = [{"id": c["id"], "type": "function",
                              "function": {"name": c["name"], "arguments": c["arguments"]}}
                             for c in reply["tool_calls"]]
    return msg

def run_agent(spec, task, registry, llm, permissions=None, trace=None,
              context_budget=6000, max_tool_chars=3000):
    """Run one agent on one task. Returns {"final", "stop", "steps", "messages", "trace"}."""
    permissions = permissions or Permissions()
    trace = trace or Trace(spec.name)
    messages = [{"role": "system", "content": spec.system_prompt}, {"role": "user", "content": task}]
    tool_schemas = registry.schemas(spec.tool_names)
    last_signature, repeats = None, 0

    for step in range(1, spec.max_steps + 1):
        messages, stubbed = compact(messages, context_budget)
        if stubbed:
            trace.add("context", step=step, stubbed=stubbed)

        t0 = time.time()
        reply = llm(messages, tool_schemas)
        trace.add("llm", step=step, ms=round((time.time() - t0) * 1000), cached=reply.get("cached", False),
                  prompt_tokens=reply["usage"].get("prompt_tokens", 0),
                  completion_tokens=reply["usage"].get("completion_tokens", 0),
                  asked=[c["name"] for c in reply["tool_calls"]], text=reply["content"][:300])
        messages.append(_assistant_message(reply))

        if not reply["tool_calls"]:
            return {"final": reply["content"], "stop": "final", "steps": step, "messages": messages, "trace": trace}

        for c in reply["tool_calls"]:
            tool, args, status = None, {}, "ok"
            try:
                args = json.loads(c["arguments"] or "{}")
                if not isinstance(args, dict):
                    raise ValueError("not an object")
            except ValueError:
                output, status = "ERROR: arguments were not valid JSON. Send a single JSON object.", "error"
            else:
                tool = registry.get(c["name"]) if c["name"] in spec.tool_names else None
                signature = c["name"] + json.dumps(args, sort_keys=True)
                repeats = repeats + 1 if signature == last_signature else 1
                last_signature = signature
                if tool is None:
                    output, status = f"ERROR: unknown tool '{c['name']}'. Available tools: {', '.join(spec.tool_names)}.", "error"
                elif repeats >= 3:
                    output, status = "ERROR: you repeated the same call three times in a row. Try a different action.", "error"
                else:
                    allowed, reason = permissions.check(tool, args)
                    if not allowed:
                        output, status = "BLOCKED: " + reason, "blocked"
                    else:
                        try:
                            output = str(tool.fn(**args))
                            if output.startswith("ERROR"):
                                status = "error"
                        except TypeError as e:
                            output, status = f"ERROR: bad arguments for {tool.name}: {e}", "error"
                        except Exception as e:
                            output, status = f"ERROR: {type(e).__name__}: {e}", "error"
            output = clip(output, max_tool_chars)
            trace.add("tool", step=step, tool=c["name"], args=args, status=status, result=output[:600])
            messages.append({"role": "tool", "tool_call_id": c["id"], "content": output})
            if tool is not None and tool.terminal and status == "ok":
                return {"final": output, "stop": "terminal_tool", "steps": step, "messages": messages, "trace": trace}

    return {"final": "", "stop": "max_steps", "steps": spec.max_steps, "messages": messages, "trace": trace}

# export: quixbugs
QUIX = "data/QuixBugs"

def quix_tasks(root=QUIX):
    return sorted(f[5:-3] for f in os.listdir(os.path.join(root, "python_testcases"))
                  if f.startswith("test_") and f.endswith(".py"))

def _code_lines(path):
    """(line number, normalized text, original text) for each code line before the documentation block."""
    out = []
    with open(path) as f:
        for i, line in enumerate(f.read().split("\n")):
            if line.startswith('"""'):
                break
            norm = re.sub(r"\s+#.*$", "", line.rstrip())
            if norm.strip() and not norm.strip().startswith("#"):
                out.append((i + 1, norm, line.rstrip()))
    return out

def bug_info(program, root=QUIX):
    """Locate the defect: its line, the lines a reviewer may point at, and an exact-text edit that fixes it."""
    buggy_path = os.path.join(root, "python_programs", program + ".py")
    b = _code_lines(buggy_path)
    c = _code_lines(os.path.join(root, "correct_python_programs", program + ".py"))
    ops = [o for o in difflib.SequenceMatcher(None, [x[1] for x in b], [x[1] for x in c], autojunk=False).get_opcodes()
           if o[0] != "equal"]
    kind, i1, i2, j1, j2 = ops[0]
    with open(buggy_path) as f:
        lines = f.read().split("\n")
    fixed = [x[2] for x in c[j1:j2]]
    if kind == "insert":                              # a line is missing: anchor on the line before the gap
        start = b[i1 - 1][0]
        old_block, new_block = [lines[start - 1]], [lines[start - 1]] + fixed
        accept = {start} | ({b[i1][0]} if i1 < len(b) else set())
    else:
        start, end = b[i1][0], b[i2 - 1][0]
        old_block, new_block, accept = lines[start - 1:end], fixed, set(range(start, end + 1))
    old, new, lo, text = "\n".join(old_block), "\n".join(new_block), start - 1, "\n".join(lines)
    while text.count(old) != 1 and lo > 0:            # widen with earlier lines until the text is unique
        lo -= 1
        old, new = lines[lo] + "\n" + old, lines[lo] + "\n" + new
    return {"program": program, "kind": "missing line" if kind == "insert" else "wrong line",
            "line": start, "accept": sorted(accept), "old": old, "new": new}

# export: sandbox
class Sandbox:
    """A throwaway workspace holding one QuixBugs program and its tests."""
    def __init__(self, program, root=QUIX):
        self.program = program
        self.program_path = f"python_programs/{program}.py"
        self.dir = os.path.realpath(tempfile.mkdtemp(prefix="devpilot_"))
        for rel in [self.program_path, "python_programs/node.py", f"python_testcases/test_{program}.py",
                    "python_testcases/node.py", "python_testcases/load_testdata.py",
                    f"json_testcases/{program}.json", "conftest.py"]:
            src = os.path.join(root, rel)
            if os.path.exists(src):
                os.makedirs(os.path.dirname(os.path.join(self.dir, rel)), exist_ok=True)
                shutil.copy(src, os.path.join(self.dir, rel))
        self.original = self.read(self.program_path)

    def resolve(self, rel):
        path = os.path.realpath(os.path.join(self.dir, str(rel)))
        if path != self.dir and not path.startswith(self.dir + os.sep):
            raise ValueError("path is outside the workspace")
        return path

    def files(self):
        out = []
        for base, dirs, names in os.walk(self.dir):
            dirs[:] = [d for d in dirs if not d.startswith((".", "__"))]
            out += [os.path.relpath(os.path.join(base, n), self.dir) for n in names if not n.endswith(".pyc")]
        return sorted(out)

    def read(self, rel):
        with open(self.resolve(rel)) as f:
            return f.read()

    def write(self, rel, text):
        with open(self.resolve(rel), "w") as f:
            f.write(text)

    def run_tests(self, timeout=15):
        """Returns (passed, output)."""
        cmd = [sys.executable, "-m", "pytest", f"python_testcases/test_{self.program}.py",
               "-q", "-x", "--tb=short", "-p", "no:cacheprovider"]
        try:
            p = subprocess.run(cmd, cwd=self.dir, capture_output=True, text=True, timeout=timeout,
                               env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        except subprocess.TimeoutExpired:
            return False, f"TIMEOUT: the tests did not finish within {timeout} seconds (possible infinite loop)."
        return p.returncode == 0, (p.stdout + p.stderr)[-1800:]

    def diff(self):
        now = self.read(self.program_path)
        return "".join(difflib.unified_diff(self.original.splitlines(True), now.splitlines(True), "before", "after", n=0))

    def close(self):
        shutil.rmtree(self.dir, ignore_errors=True)

# export: coding_tools
def make_coding_tools(sandbox):
    def list_files():
        return "\n".join(sandbox.files())

    def read_file(path):
        return "\n".join(f"{i:>3} | {line}" for i, line in enumerate(sandbox.read(path).split("\n"), 1))

    def edit_file(path, old, new):
        text = sandbox.read(path)
        count = text.count(old)
        if count == 0:
            return "ERROR: the old text was not found. Copy it exactly from the file, without line numbers."
        if count > 1:
            return f"ERROR: the old text appears {count} times. Include more surrounding text so it matches exactly once."
        sandbox.write(path, text.replace(old, new))
        return f"edited {path}: 1 replacement made"

    def run_tests():
        passed, output = sandbox.run_tests()
        return ("TESTS PASSED\n" if passed else "TESTS FAILED\n") + output

    path_arg = {"path": {"type": "string", "description": "Path relative to the workspace root"}}
    return ToolRegistry([
        Tool("list_files", "List all files in the workspace.", schema(), list_files, "read"),
        Tool("read_file", "Read a file. Lines are shown as 'number | text'.", schema(path_arg, ["path"]), read_file, "read"),
        Tool("edit_file", "Replace one exact piece of text in a file. 'old' must match the file exactly "
                          "(without line numbers) and appear only once.",
             schema(dict(path_arg, old={"type": "string", "description": "Exact text to replace"},
                         new={"type": "string", "description": "Replacement text"}), ["path", "old", "new"]),
             edit_file, "write"),
        Tool("run_tests", "Run the tests for the program and return the result.", schema(), run_tests, "execute"),
    ])

def only_program_file(sandbox):
    """Validator: edits are allowed only in the program under repair."""
    def validate(tool, args):
        if tool.name == "edit_file" and os.path.normpath(str(args.get("path", ""))) != os.path.normpath(sandbox.program_path):
            return f"edits are only allowed in {sandbox.program_path}; tests and other files are read-only"
        return None
    return validate

CODING_AGENT = AgentSpec(
    name="coding",
    description="Fixes a bug in a Python program so that its failing tests pass.",
    system_prompt=("You are a coding agent. A Python program has a bug and its tests fail. Fix the bug.\n"
                   "Work in this order: run the tests, read the program, make the smallest edit that fixes the bug, "
                   "run the tests again. If they still fail, read the output and try again.\n"
                   "Change only the program, never the tests. Most bugs need a one-line change.\n"
                   "When the tests pass, reply with one sentence describing the fix and stop."),
    tool_names=["list_files", "read_file", "edit_file", "run_tests"],
    max_steps=12)

# export: coding_eval
def solve_bug(program, llm, spec=None):
    """Run the coding agent on one QuixBugs program. The harness, not the model, decides whether it is fixed."""
    spec = spec or CODING_AGENT
    sandbox, trace = Sandbox(program), Trace("coding", program)
    try:
        task = f"The tests for {sandbox.program_path} are failing. Find and fix the bug."
        result = run_agent(spec, task, make_coding_tools(sandbox), llm, trace=trace,
                           permissions=Permissions(ALLOW_ALL, [only_program_file(sandbox)]))
        fixed, _ = sandbox.run_tests()
        row = {"program": program, "fixed": fixed, "stop": result["stop"], "steps": result["steps"],
               "patch": sandbox.diff(), "trace": trace}
        row.update(trace.stats())
        return row
    finally:
        sandbox.close()

def single_shot_fix(program, llm, with_test_output=False):
    """Baseline with no loop and no tools: one model call that must return the corrected file."""
    sandbox, t0 = Sandbox(program), time.time()
    try:
        prompt = f"This Python program has a bug.\n\n```python\n{sandbox.original}\n```\n"
        if with_test_output:
            prompt += f"\nIts tests fail with this output:\n{sandbox.run_tests()[1]}\n"
        prompt += "\nReturn the complete corrected program in one ```python code block and nothing else."
        reply = llm([{"role": "system", "content": "You fix bugs in Python programs."},
                     {"role": "user", "content": prompt}], None)
        match = re.search(r"```(?:python)?\s*\n(.*?)```", reply["content"], re.S)
        fixed = False
        if match:
            sandbox.write(sandbox.program_path, match.group(1))
            fixed, _ = sandbox.run_tests()
        return {"program": program, "fixed": fixed, "steps": 1, "llm_calls": 1,
                "prompt_tokens": reply["usage"].get("prompt_tokens", 0),
                "completion_tokens": reply["usage"].get("completion_tokens", 0),
                "seconds": round(time.time() - t0, 2)}
    finally:
        sandbox.close()

def oracle_coder(program):
    """A scripted 'model' that knows the fix. Used to verify the harness, tools, and scoring."""
    info, path = bug_info(program), f"python_programs/{program}.py"
    return ScriptedLLM([call("run_tests"), call("read_file", path=path),
                        call("edit_file", path=path, old=info["old"], new=info["new"]),
                        call("run_tests"), say("Fixed.")])

# export: eval_utils
def run_eval(fn, items, label):
    """Apply fn to each item, stopping cleanly if the model becomes unavailable."""
    rows = []
    for i, item in enumerate(items, 1):
        try:
            rows.append(fn(item))
        except LLMError as e:
            print(f"  {label}: stopped after {len(rows)} items ({e})")
            break
        if i % 5 == 0:
            print(f"  {label}: {i}/{len(items)} done")
    return rows

def summarize(rows, key, label):
    n = max(len(rows), 1)
    return {"system": label, "tasks": len(rows), "success": sum(bool(r[key]) for r in rows),
            "rate": round(sum(bool(r[key]) for r in rows) / n, 3),
            "avg_llm_calls": round(sum(r.get("llm_calls", 0) for r in rows) / n, 1),
            "avg_tokens": round(sum(r.get("prompt_tokens", 0) + r.get("completion_tokens", 0) for r in rows) / n),
            "avg_seconds": round(sum(r.get("seconds", 0) for r in rows) / n, 1)}

# export: mcp_client
class MCPError(Exception):
    pass

class MCPClient:
    """Minimal MCP client over stdio: initialize, tools/list, tools/call."""
    def __init__(self, command, protocol_version="2025-06-18"):
        self.log, self._id = [], 0
        self.proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self.server = self.request("initialize", {"protocolVersion": protocol_version, "capabilities": {},
                                                  "clientInfo": {"name": "devpilot-harness", "version": "0.1.0"}})
        self._send({"jsonrpc": "2.0", "method": "notifications/initialized"})

    def _send(self, msg):
        self.log.append(("->", msg))
        self.proc.stdin.write(json.dumps(msg) + "\n")
        self.proc.stdin.flush()

    def request(self, method, params=None):
        self._id += 1
        msg = {"jsonrpc": "2.0", "id": self._id, "method": method}
        if params is not None:
            msg["params"] = params
        self._send(msg)
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise MCPError("the server closed the connection")
            reply = json.loads(line)
            self.log.append(("<-", reply))
            if reply.get("id") == self._id:
                if "error" in reply:
                    raise MCPError(reply["error"].get("message", "error"))
                return reply["result"]

    def list_tools(self):
        return self.request("tools/list")["tools"]

    def call_tool(self, name, arguments=None):
        """Returns (text, is_error)."""
        result = self.request("tools/call", {"name": name, "arguments": arguments or {}})
        text = "\n".join(c.get("text", "") for c in result.get("content", []) if c.get("type") == "text")
        return text, bool(result.get("isError"))

    def close(self):
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=3)
        except Exception:
            self.proc.kill()

def mcp_registry(client, risks=None):
    """Turn the tools an MCP server advertises into harness tools."""
    risks = risks or {}
    registry = ToolRegistry()
    for t in client.list_tools():
        def fn(_name=t["name"], **arguments):
            text, is_error = client.call_tool(_name, arguments)
            return text if not is_error or text.startswith("ERROR") else "ERROR: " + text
        registry.add(Tool(t["name"], t.get("description", ""), t.get("inputSchema") or schema(), fn,
                          risks.get(t["name"], "execute")))
    return registry

def select_only(tool, args):
    """Harness-side validator: refuse anything that is not a single SELECT before it reaches the server."""
    if tool.name != "run_query":
        return None
    sql = re.sub(r"--[^\n]*", " ", str(args.get("sql", ""))).strip().rstrip(";").strip()
    if ";" in sql or not re.match(r"(?is)^(select|with)\b", sql):
        return "only a single SELECT statement is allowed"
    return None

DB_RISKS = {"list_tables": "read", "describe_table": "read", "sample_rows": "read", "run_query": "execute"}

def start_db_server(db_path="data/chinook.sqlite", script="db_server.py"):
    return MCPClient([sys.executable, script, db_path])

# export: data_agent
DATA_AGENT = AgentSpec(
    name="data",
    description="Answers questions about the store database (customers, invoices, sales, tracks, artists) by writing and running SQL.",
    system_prompt=("You answer questions about a SQLite database by using the tools.\n"
                   "Work in this order: call list_tables, call describe_table for the tables you need, "
                   "then run one SELECT query that answers the question. Use sample_rows if you need to see how values are stored.\n"
                   "If a query fails, read the error and fix the query. Only SELECT is allowed. Results are limited to 50 rows, "
                   "so aggregate in SQL instead of reading raw rows.\n"
                   "When the query result answers the question, reply in one or two sentences with the exact values and stop."),
    tool_names=["list_tables", "describe_table", "sample_rows", "run_query"],
    max_steps=10)

def run_sql(sql, db_path="data/chinook.sqlite", limit=200):
    con = sqlite3.connect("file:" + db_path + "?mode=ro", uri=True)
    try:
        return con.execute(sql).fetchmany(limit)
    finally:
        con.close()

def _canon(v):
    """Normalize one value so that 5, 5.0 and '5' compare equal, and floats compare at 2 decimals."""
    if v is None:
        return "null"
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return str(int(v)) if float(v).is_integer() else f"{v:.2f}"
    s = str(v).strip().lower()
    try:
        f = float(s)
        return str(int(f)) if f.is_integer() else f"{f:.2f}"
    except ValueError:
        return s

def rows_match(pred, gold):
    """Returns (strict, lenient). Strict: same rows and same columns, in any order.
    Lenient: same number of rows, and every expected row is contained in a returned row (extra columns allowed)."""
    p = sorted(sorted(_canon(v) for v in row) for row in pred)
    g = sorted(sorted(_canon(v) for v in row) for row in gold)
    if p == g:
        return True, True
    if len(p) != len(g):
        return False, False
    remaining = [Counter(row) for row in p]
    for row in g:
        need = Counter(row)
        hit = next((i for i, have in enumerate(remaining) if not need - have), None)
        if hit is None:
            return False, False
        remaining.pop(hit)
    return False, True

def last_query(trace):
    for e in reversed(trace.events):
        if e["kind"] == "tool" and e["tool"] == "run_query" and e["status"] == "ok":
            return e["args"].get("sql")
    return None

def score_sql(sql, gold_sql, db_path="data/chinook.sqlite"):
    if not sql:
        return False, False
    try:
        return rows_match(run_sql(sql, db_path), run_sql(gold_sql, db_path))
    except sqlite3.Error:
        return False, False

def answer_question(question, llm, tools, spec=None, task_id="q"):
    """Run the data agent on one question. `tools` is the registry built from the MCP server."""
    trace = Trace("data", str(task_id))
    result = run_agent(spec or DATA_AGENT, question, tools, llm, trace=trace,
                       permissions=Permissions({"read": "allow", "execute": "allow"}, [select_only]))
    row = {"question": question, "answer": result["final"], "sql": last_query(trace),
           "stop": result["stop"], "steps": result["steps"], "trace": trace}
    row.update(trace.stats())
    return row

def eval_question(item, llm, tools, db_path="data/chinook.sqlite"):
    row = answer_question(item["question"], llm, tools, task_id=item["id"])
    row["strict"], row["lenient"] = score_sql(row["sql"], item["sql"], db_path)
    row.update(id=item["id"], difficulty=item["difficulty"])
    return row

def schema_text(db_path="data/chinook.sqlite"):
    con = sqlite3.connect("file:" + db_path + "?mode=ro", uri=True)
    try:
        return "\n\n".join(r[0] for r in con.execute("SELECT sql FROM sqlite_master WHERE type = 'table' AND sql IS NOT NULL ORDER BY name"))
    finally:
        con.close()

def single_shot_sql(item, llm, db_path="data/chinook.sqlite"):
    """Baseline with no loop: the whole schema in the prompt, one model call, one query, no chance to fix errors."""
    t0 = time.time()
    reply = llm([{"role": "system", "content": "You write SQLite queries."},
                 {"role": "user", "content": f"Schema:\n{schema_text(db_path)}\n\nQuestion: {item['question']}\n\n"
                                             "Return one SQLite SELECT query in a ```sql code block and nothing else."}], None)
    match = re.search(r"```(?:sql)?\s*\n(.*?)```", reply["content"], re.S)
    sql = (match.group(1) if match else reply["content"]).strip()
    strict, lenient = score_sql(sql, item["sql"], db_path)
    return {"id": item["id"], "difficulty": item["difficulty"], "question": item["question"], "sql": sql,
            "strict": strict, "lenient": lenient, "steps": 1, "llm_calls": 1,
            "prompt_tokens": reply["usage"].get("prompt_tokens", 0),
            "completion_tokens": reply["usage"].get("completion_tokens", 0), "seconds": round(time.time() - t0, 2)}

def oracle_analyst(item):
    """A scripted 'model' that runs the reference query. Verifies the MCP path and the scoring."""
    return ScriptedLLM([call("list_tables"), call("run_query", sql=item["sql"]), say("See the query result.")])

# export: review_agent
REVIEW_AGENT = AgentSpec(
    name="review",
    description="Reviews a Python program without changing it and reports the line most likely to contain a bug.",
    system_prompt=("You are a code reviewer. Read the program and find the single line of code most likely to be wrong.\n"
                   "The program is short and its code contains exactly one defect. The text block at the bottom of the file "
                   "is documentation that describes the intended behavior: use it to judge the code.\n"
                   "Finish by calling report_finding with the line number and a one-sentence explanation. "
                   "If a line of code is missing, report the line just before where it should be."),
    tool_names=["read_file", "report_finding"],
    max_steps=5)

def make_review_tools(sandbox, findings):
    n_lines = len(sandbox.read(sandbox.program_path).split("\n"))

    def read_file(path):
        return "\n".join(f"{i:>3} | {line}" for i, line in enumerate(sandbox.read(path).split("\n"), 1))

    def report_finding(line, explanation=""):
        if isinstance(line, bool) or not isinstance(line, int) or not 1 <= line <= n_lines:
            return f"ERROR: line must be a whole number between 1 and {n_lines}."
        findings.append({"line": line, "explanation": str(explanation)})
        return f"finding recorded for line {line}"

    return ToolRegistry([
        Tool("read_file", "Read a file. Lines are shown as 'number | text'.",
             schema({"path": {"type": "string"}}, ["path"]), read_file, "read"),
        Tool("report_finding", "Report the line most likely to contain the bug. This ends the review.",
             schema({"line": {"type": "integer", "description": "Line number in the program file"},
                     "explanation": {"type": "string", "description": "One sentence on what is wrong"}}, ["line", "explanation"]),
             report_finding, "read", terminal=True),
    ])

def review_program(program, llm, spec=None):
    sandbox, trace, findings = Sandbox(program), Trace("review", program), []
    try:
        result = run_agent(spec or REVIEW_AGENT, f"Review {sandbox.program_path}.", make_review_tools(sandbox, findings),
                           llm, trace=trace, permissions=Permissions({"read": "allow"}))
        truth = bug_info(program)
        line = findings[-1]["line"] if findings else None
        row = {"program": program, "line": line, "truth": truth["line"],
               "explanation": findings[-1]["explanation"] if findings else "",
               "hit": line in truth["accept"],
               "near": line is not None and any(abs(line - a) <= 1 for a in truth["accept"]),
               "stop": result["stop"], "steps": result["steps"], "trace": trace}
        row.update(trace.stats())
        return row
    finally:
        sandbox.close()

def oracle_reviewer(program):
    path = f"python_programs/{program}.py"
    return ScriptedLLM([call("read_file", path=path), call("report_finding", line=bug_info(program)["line"], explanation="known defect")])

# export: router
REGISTRY = [
    {"name": "coding", "description": CODING_AGENT.description,
     "examples": ["Fix the failing tests in gcd", "quicksort is broken, repair it"]},
    {"name": "review", "description": REVIEW_AGENT.description,
     "examples": ["Review mergesort and point at the suspicious line", "Where is the bug in flatten? Do not change it"]},
    {"name": "data", "description": DATA_AGENT.description,
     "examples": ["Which country has the most customers?", "What was total revenue in 2023?"]},
]

_CODING_WORDS = ["fix", "repair", "patch", "debug", "failing", "fails", "broken", "tests pass", "correct the code", "resolve"]
_REVIEW_WORDS = ["review", "inspect", "audit", "look over", "look at", "which line", "where is the bug", "what is wrong",
                 "feedback", "point out", "point at", "check ", "report any"]
_NO_EDIT_WORDS = ["don't fix", "do not fix", "do not change", "don't change", "without editing", "without changing", "just tell me"]
_DATA_WORDS = ["how many", "how much", "which country", "revenue", "customer", "invoice", "sales", "sold", "spend", "spent",
               "genre", "artist", "album", "track", "employee", "playlist", "media type", "catalog", "average", "total", "top "]

def extract_program(text, tasks=None):
    """Find a known program name in a request, written with underscores or with spaces."""
    low = " " + re.sub(r"[^a-z0-9_]+", " ", text.lower()) + " "
    for name in sorted(tasks or quix_tasks(), key=len, reverse=True):
        if f" {name} " in low or f" {name.replace('_', ' ')} " in low or f" {name} py " in low:
            return name
    return None

def rule_route(request):
    low = " " + request.lower() + " "
    coding = sum(w in low for w in _CODING_WORDS)
    review = sum(w in low for w in _REVIEW_WORDS) + 3 * any(w in low for w in _NO_EDIT_WORDS)
    data = sum(w in low for w in _DATA_WORDS)
    if max(coding, review, data) == 0:
        return "none"
    if extract_program(request):                      # a program is named, so this is about code, not the database
        return "review" if review > coding else "coding"
    if data >= max(coding, review):
        return "data"
    return "review" if review > coding else "coding"

ROUTER_PROMPT = ("You route a developer's request to one specialist agent.\n\nAgents:\n{agents}\n\n"
                 "Reply with only a JSON object: {{\"agent\": \"<name>\"}}. "
                 "Use \"none\" if the request does not fit any agent.")

def llm_route(request, llm, registry=None):
    registry = registry or REGISTRY
    agents = "\n".join(f"- {a['name']}: {a['description']} Examples: {'; '.join(a['examples'])}" for a in registry)
    try:
        reply = llm([{"role": "system", "content": ROUTER_PROMPT.format(agents=agents)},
                     {"role": "user", "content": request}], None)
        choice = json.loads(re.search(r"\{.*\}", reply["content"], re.S).group(0)).get("agent")
        if choice in [a["name"] for a in registry] + ["none"]:
            return choice, "llm"
    except LLMError:
        raise
    except Exception:
        pass
    return rule_route(request), "rules (fallback)"

def route(request, llm=None):
    """Returns (agent name, which router decided)."""
    if llm is None:
        return rule_route(request), "rules"
    return llm_route(request, llm)

def score_router(cases, route_fn):
    misses = [(c["request"], c["agent"], got) for c in cases for got in [route_fn(c["request"])] if got != c["agent"]]
    return 1 - len(misses) / len(cases), misses

# export: devpilot
class DevPilot:
    """One entry point: routes a request to an agent and runs it on the shared harness."""
    def __init__(self, llm=None, llm_router=True, db_path="data/chinook.sqlite", server_script="db_server.py"):
        self.llm, self.llm_router = llm, llm_router
        self.db_path, self.server_script = db_path, server_script
        self._db, self._db_tools = None, None

    def db_tools(self):
        if self._db is None:
            self._db = start_db_server(self.db_path, self.server_script)
            self._db_tools = mcp_registry(self._db, DB_RISKS)
        return self._db_tools

    def handle(self, request, llm=None):
        llm = llm or self.llm or llm_call
        agent, routed_by = route(request, llm if self.llm_router else None)
        out = {"request": request, "agent": agent, "routed_by": routed_by}
        if agent == "none":
            out["answer"] = ("I can fix a failing program, review a program, or answer questions about the store database. "
                             "Which would you like?")
            return out
        if agent in ("coding", "review"):
            program = extract_program(request)
            if program is None:
                out["answer"] = "Which program do you mean? For example: " + ", ".join(quix_tasks()[:5]) + "."
                return out
            if agent == "coding":
                row = solve_bug(program, llm)
                out["answer"] = ("Fixed: the tests pass now.\n" if row["fixed"] else "Not fixed: the tests still fail.\n") + row["patch"]
                out["success"] = row["fixed"]
            else:
                row = review_program(program, llm)
                out["answer"] = (f"Line {row['line']}: {row['explanation']}" if row["line"] else "No finding was reported.")
                out["success"] = row["line"] is not None
            out["program"] = program
        else:
            row = answer_question(request, llm, self.db_tools())
            out["answer"], out["sql"], out["success"] = row["answer"], row["sql"], row["sql"] is not None
        out["stats"] = {k: row[k] for k in ("steps", "llm_calls", "tool_calls", "prompt_tokens", "completion_tokens", "seconds")}
        return out

    def close(self):
        if self._db is not None:
            self._db.close()
            self._db = None
