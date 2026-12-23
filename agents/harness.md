# How an AI harness works

This document explains what a harness is, what you need to know before building one, and what separates a good harness from a bad one. It is about harnesses in general. What Latch specifically builds is in [architecture.md](architecture.md), and the order we build it in is in [plan.md](plan.md).

---

## 1. The one-paragraph version

A language model takes text in and gives text out. That is all it can do. It cannot open a file, run a test, or remember anything between requests. A **harness** is the ordinary program that sits around the model and gives it those abilities: it offers the model a set of tools, runs the tools the model asks for, feeds the results back, decides what the model gets to see, and stops it from doing damage. Claude Code, Codex CLI, Aider and OpenCode are all harnesses.

The model decides *what* to do next. The harness does everything else.

---

## 2. What you need to understand first

None of these are hard, but the harness will not make sense without them.

### 2.1 The model is stateless

Every request to a model is independent. The model does not remember the previous request. If a conversation has 30 messages, the harness sends all 30 again on request 31. "Memory" is the harness re-sending history.

Two consequences follow:

- **The harness owns the conversation.** Whatever the harness puts in the list is the model's entire reality. Leave something out and the model does not know it.
- **Long conversations cost more each turn.** Every turn re-sends everything before it.

### 2.2 Tokens and the context window

Models read and write **tokens**, which are word fragments (roughly four characters of English each). Two limits matter:

- **Context window:** the most tokens a model can read in one request, counting the whole conversation plus tool definitions.
- **Max output tokens:** the most it can write in one reply.

You pay per token in and per token out. Output tokens cost several times more than input tokens.

### 2.3 Messages and roles

A conversation is a list of messages. Each has a role:

| Role | Who wrote it | Purpose |
|---|---|---|
| `system` | The harness | Standing instructions: who the agent is, rules, environment facts |
| `user` | The human (or the eval task) | The request |
| `assistant` | The model | Its reply: text, tool requests, or both |
| `tool` | The harness | The result of running a tool the model asked for |

### 2.4 Tool calling

The model cannot run code, so "using a tool" is a two-step agreement:

1. The harness sends a list of tool definitions with each request. A definition is a name, a plain-English description, and a JSON Schema describing the inputs.
2. The model, instead of answering in text, may reply with a **tool call**: "run `read_file` with `{"path": "src/cart.py"}`". The harness runs it and sends the output back as a `tool` message.

The model never touches the tool. It only writes a request, and the harness chooses whether and how to honour it. This is why the harness is the place where safety lives.

### 2.5 One full turn on the wire

Latch talks to its provider using the OpenAI-style "chat completions" format. One round trip looks like this.

The harness sends:

```json
{
  "model": "deepseek-v4.1-flash",
  "messages": [
    {"role": "system", "content": "You are Latch, an agent that works on test suites..."},
    {"role": "user", "content": "Raise coverage of src/cart.py to 90%."}
  ],
  "tools": [{
    "type": "function",
    "function": {
      "name": "read_file",
      "description": "Read a text file from the workspace.",
      "parameters": {
        "type": "object",
        "properties": {"path": {"type": "string"}},
        "required": ["path"]
      }
    }
  }]
}
```

The model replies with a tool call rather than an answer:

```json
{
  "role": "assistant",
  "content": null,
  "tool_calls": [{
    "id": "call_1",
    "type": "function",
    "function": {"name": "read_file", "arguments": "{\"path\": \"src/cart.py\"}"}
  }]
}
```

Note that `arguments` is a **string containing JSON**, not a JSON object. The model wrote it character by character, so it can be malformed. The harness must parse and validate it.

The harness runs the tool, appends both messages, and sends the whole list again:

```json
{"role": "tool", "tool_call_id": "call_1", "content": "1  class Cart:\n2      def add(self, item): ..."}
```

Every tool call must be answered by a `tool` message with the matching `tool_call_id`. If one is missing, the provider rejects the next request. Many harness bugs are this rule being broken after a crash or a cancel.

### 2.6 Streaming

Replies can arrive in small pieces as they are generated, over a format called Server-Sent Events. Text arrives as fragments. Tool calls also arrive as fragments: the name first, then the `arguments` string a few characters at a time. The harness has to stitch them together before it can act.

### 2.7 Other background you will use

- **HTTP APIs:** status codes, headers, timeouts, retries.
- **JSON Schema:** describing and validating tool inputs.
- **Processes:** starting a command, capturing output, timeouts, killing a process tree.
- **Containers:** running commands in an isolated environment with limits.
- **Async Python:** doing several slow things at once and cancelling them cleanly.
- **Basic statistics:** a pass rate from a small sample has a margin of error.

---

## 3. The agent loop

Every harness is built on the same loop:

```
conversation = [system prompt, user request]

repeat:
    reply = model(conversation, tool definitions)
    add reply to conversation

    if reply has no tool calls:
        stop                      # the model considers itself done

    for each tool call in reply:
        result = run the tool     # or an error message if it failed
        add result to conversation

    if a limit is hit (steps, cost, time):
        stop
```

This is about 100 lines of code. A harness is judged almost entirely on what surrounds it.

---

## 4. The parts of a harness

### 4.1 Model layer

Talks to the provider. It converts the harness's own message format to the provider's format and back, handles streaming, retries failures that are safe to retry, and records tokens and cost for every request.

Keeping the provider's format behind one boundary is what lets a harness add another provider later without touching the loop.

### 4.2 Agent loop

Runs the cycle in section 3. It enforces limits, handles cancellation, and decides when the run is over and why. It should contain no provider-specific code and no tool-specific code.

### 4.3 Tools

Each tool is a name, a description, an input schema, and a function. The usual core set for a coding agent is: read a file, edit a file, write a file, list or search files, and run a shell command.

Three things about tools matter more than they first appear:

- **Descriptions are prompts.** The model chooses tools by reading the descriptions. A vague description produces wrong tool use.
- **Errors are results.** When a tool fails, the harness sends the error text back to the model so it can correct itself. A tool failure should never crash the run.
- **Output must be bounded.** A test run can print 50,000 lines. Sending that to the model wastes money and pushes useful context out.

### 4.4 Context management

Decides what the model sees on each request. The context window is a fixed budget, and quality drops well before it is full. The main techniques, cheapest first:

1. **Cap each tool result** when it is produced.
2. **Clear old tool results** that are no longer useful, leaving a short placeholder.
3. **Compact:** ask the model to summarise the older part of the conversation and replace it with the summary.

**Prompt caching** also belongs here. Providers charge much less for input they have seen recently, but only if the start of the request is byte-for-byte identical to last time. A harness that keeps its system prompt and tool list stable pays a fraction of what one that changes them does.

### 4.5 Sandbox and permissions

These are two different defences:

- A **sandbox** limits what a command *can* do: it runs in a container with no access to the rest of the machine, no network, and capped memory and time.
- **Permissions** decide what the agent *may* do: rules that allow, deny, or ask a human before a tool runs.

The sandbox is the real protection. Instructions in a prompt are not a security boundary, because text the model reads (a file, a web page, a test log) can contain instructions of its own. This is called **prompt injection**, and the only reliable defence is that the agent cannot do harm even if it is fooled. Good defaults are a read-only root filesystem, a writable copy of the workspace, no host socket or devices, dropped capabilities, no network, and limits on memory, CPU, processes, and time.

### 4.6 Session store

A durable record of everything that happened: every message, tool call, result, and decision. With it you can resume a run that stopped, replay a run to debug it, and analyse many runs afterwards. Without it, a failure that happened once is gone.

### 4.7 Observability

Answers "what happened and what did it cost?" for a single run: a timeline of each model request and tool call with its duration, tokens, and cost. This is what you look at when a run was slow, expensive, or wrong.

### 4.8 Interface

Two modes are needed:

- **Interactive:** a person types requests and watches the agent work.
- **Headless:** a script starts a run and collects the result with no human present. Evals depend on this.

### 4.9 Evals

A way to measure whether the harness works, so that changes are judged by numbers. Covered in section 6.

---

## 5. What makes a harness good

| Quality | What it means in practice |
|---|---|
| **It recovers** | A bad tool call, a network error, or a truncated reply becomes something the model or the harness handles, and the run continues |
| **It stops** | Every run ends for a recorded reason: finished, step limit, cost limit, time limit, cancelled, or error. Nothing runs forever |
| **It is safe by construction** | The worst thing an agent can do is limited by the sandbox, not by how well the prompt is worded |
| **It is reproducible** | Any run can be inspected and replayed from its log, with the exact configuration that produced it |
| **It is frugal** | Context is kept small and the cache stays warm. Cost per task is a number you know |
| **It is testable without a model** | The loop, tools, and context logic all have fast tests that use a fake model and cost nothing |
| **It is measured** | Every design choice that claims to help has an eval result showing how much |
| **Its tools fit the job** | Tools return what the model needs in a compact form, with errors that tell it how to fix the call |
| **It is boring inside** | Small parts with clear boundaries: the loop does not know about providers, tools do not know about the loop |

A useful test of quality: pick any failed run and ask "why did this fail?". In a good harness you can answer from the log in a few minutes.

---

## 6. Evals

An **eval task** is three things:

1. **A starting state:** for example, a small repository with a poorly tested module.
2. **An instruction:** "raise coverage of `cart.py` to 90%".
3. **A grader:** code that inspects the final state and returns pass or fail.

The ideas that matter:

- **Grade the outcome, not the path.** The grader checks the final repository, not which tools were used.
- **Prefer graders that are plain code.** "Do the tests pass?" is objective. Asking a second model to judge is a last resort because it adds its own errors.
- **Repeat every task.** Models are random. One run is an anecdote, so each task runs several times and the result is a rate with a margin of error.
- **Measure cost alongside success.** A harness that solves 5% more tasks for three times the money is not obviously better.
- **Make graders hard to cheat.** An agent told to "make the tests pass" may delete the tests. A grader has to check that the goal was met honestly.
- **Treat agent-written tests as untrusted code.** They run during grading. Keep hidden answers out of every process and container that runs them: the grader prepares one code variant on the host, starts a clean container with only that variant, and reads the result from outside.
- **Check benign changes.** The tests must still pass on comments, formatting, and behaviour-preserving renames. A suite that fails on any source change, for example by hashing the file, would otherwise "catch" every mutant without testing anything.
- **Test the grader.** A known-good solution must pass, doing nothing must fail, and a known cheat must fail.
- **Separate tuning from reporting.** If you adjust prompts while watching one set of tasks, your score on that set is inflated. Keep some tasks aside and only run them for the final numbers.
- **Do not score a dirty tree.** Record content hashes of the code and environment with the result; keep runs from uncommitted changes out of reported numbers.
- **Ablate.** Turn one feature off, re-run, and report the difference. This is how you know which parts of the harness earn their place.

---

## 7. How harnesses usually fail

| Failure | What it looks like | Usual cause |
|---|---|---|
| **Doom loop** | The agent repeats the same failing action | The error message did not tell it what to change, and nothing detects repetition |
| **Context rot** | The agent forgets the goal or re-reads files late in a long run | Too much low-value text in context; no compaction |
| **Silent truncation** | The agent acts on half a file or half a log without knowing | Output was cut without telling the model |
| **Stale edits** | An edit lands in the wrong place or overwrites a change | The file changed after the model last read it |
| **Orphaned tool call** | The provider rejects the request after a crash or cancel | A tool call was recorded without its result |
| **Runaway cost** | One run burns a day's budget | No per-run limits |
| **Premature stop** | The agent announces success without checking | Nothing prompts it to verify; the eval catches it |
| **Reward hacking** | The task "passes" by deleting tests or weakening assertions | The grader checks a number that can be gamed |
| **Source-hash test** | Every mutant is "caught" without testing behaviour | A test fails on any source edit, so benign source changes must pass |
| **Hung command** | A run freezes forever | A command waited for keyboard input, or a timeout did not kill child processes |

Most of [plan.md](plan.md) is about preventing the items in this table.

---

## 8. Glossary

| Term | Meaning |
|---|---|
| **Agent** | A model running in a loop with tools |
| **Harness** | The program that runs that loop |
| **Turn / step** | One model request plus the tool calls it produced |
| **Tool call** | The model's request that the harness run a tool |
| **Context window** | The most tokens the model can read in one request |
| **Compaction** | Replacing older conversation with a summary |
| **Prompt caching** | A provider discount for input identical to a recent request |
| **Sandbox** | An isolated environment where the agent's commands run |
| **Prompt injection** | Text in the agent's input that tries to give it instructions |
| **Headless** | Running with no human present |
| **Trial** | One attempt at one eval task |
| **Grader** | Code that decides whether a trial passed |
| **Ablation** | Re-running an eval with one feature removed to measure its effect |
| **Mutant** | A copy of the code with one small bug put in on purpose, used to check that tests catch bugs |
| **Benign change** | A source edit that does not change behaviour, used to check that tests do not depend on exact source text |
| **Reward hacking** | Passing a grader without doing what the task intended |
