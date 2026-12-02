# Cloud planner, local coder: Claude Code + local Qwen3.6-35B-A3B

**Target machine:** MacBook Pro, Apple M5, 24 GB unified memory.

This tutorial sets up [Claude Code](https://docs.claude.com/en/docs/claude-code/overview) so that:

- **Claude** (cloud) plans the work, reviews every change and handles anything that needs judgment.
- **Qwen3.6-35B-A3B** (local, on your Mac) writes the code, one bounded step at a time.
- **Tests and checks**, not a model's say-so, decide whether a step is done.

Claude Code stays in charge the whole time. Qwen is plugged in as a tool Claude can call, `delegate`, through the [local-vibes](https://github.com/OpenSourceWTF/local-vibes) MCP server.

```
            you
             │  task
             ▼
 ┌───────────────────────┐   delegate(task, files, checks)   ┌──────────────────────┐
 │ Claude Code           │ ────────────────────────────────▶ │ local-vibes          │
 │ (Claude: plan, review)│ ◀──────────────────────────────── │ Qwen agent loop      │
 └──────────┬────────────┘   summary + git change report     │ read/edit/run, local │
            │                                                └──────────┬───────────┘
            │ runs checks, reviews diff, fixes or re-delegates          │
            ▼                                                           ▼
       your project  ◀───────────────── edits files ─────────────  mlx-openai-server
                                                                 Qwen3.6-35B-A3B (MLX)
```

## What's in this repository

| Path | What it is |
| --- | --- |
| `README.md` | This tutorial |
| [`bin/qwen`](bin/qwen) | Starts, stops and checks the local Qwen server |
| [`templates/CLAUDE.md`](templates/CLAUDE.md) | Delegation rules to copy into your project |

> **Status warning.** local-vibes and the 3-bit model build used here are community projects. Check diffs before committing, especially while you're getting a feel for how reliable the local model is.

---

## Daily use (after setup)

```bash
qwen start                 # load the local model (stays running in the background)
cd ~/path/to/your-project
claude                     # start Claude Code
```

In Claude Code:

1. Press **Shift+Tab** until plan mode is on, describe the task, and approve the plan Claude proposes.
2. Say **"Implement the plan, delegating each step to the local model."** (The project's `CLAUDE.md`, set up in step 7, tells Claude how.)
3. Watch Claude delegate a step, read the result, run the checks and move on, or fix the step.
4. Look at `git diff` and commit.

When you're done for the day: `qwen stop` frees about 13 GB of memory.

---

## Contents

1. [Why this architecture](#1-why-this-architecture)
2. [Why this model, and the memory budget](#2-why-this-model-and-the-memory-budget)
3. [Prerequisites](#3-prerequisites)
4. [Serve Qwen3.6-35B-A3B with MLX](#4-serve-qwen36-35b-a3b-with-mlx)
5. [Install Claude Code](#5-install-claude-code)
6. [Connect Qwen to Claude Code with local-vibes](#6-connect-qwen-to-claude-code-with-local-vibes)
7. [Tell Claude how to delegate (CLAUDE.md)](#7-tell-claude-how-to-delegate-claudemd)
8. [Smoke test](#8-smoke-test)
9. [Run the planner-coder loop](#9-run-the-planner-coder-loop)
10. [Troubleshooting](#10-troubleshooting)
11. [Routing rules cheat sheet](#11-routing-rules-cheat-sheet)

---

## 1. Why this architecture

**Claude Code is the orchestrator; Qwen is a tool.** Claude Code can't run its own subagents on a different model, so the local model is attached as an MCP tool instead. local-vibes exposes one tool, `delegate(task, working_dir, read_only, temperature, lane)`. When Claude calls it, Qwen runs its own small agent loop with `read_file`, `list_dir`, `grep`, `write_file`, `edit_file`, `run_bash` and `finish`, then returns a summary plus a git change report (`git diff --stat` and untracked files).

**Why not route Claude Code itself to Qwen** (for example with claude-code-router)? That would run Claude Code's whole agent loop on the local model. Claude Code's built-in instructions and tool definitions are long, and on 24 GB Qwen is capped at 16K tokens of context, so they would crowd out the actual work. A delegated task gives Qwen a short, self-contained brief, which fits.

**What you get:**

- Claude does the reasoning-heavy parts: understanding the codebase, planning and reviewing.
- Qwen does the volume: writing the code for each well-specified step, locally and at no API cost.
- Claude checks every delegated result before moving on, so review is built into the loop.

## 2. Why this model, and the memory budget

**Qwen3.6-35B-A3B** is a Mixture-of-Experts model: 35B parameters in total, about 3B used per token. Qwen reports 73.4 on SWE-bench Verified and 51.5 on Terminal-Bench 2.0. Because only about 3B parameters are read per token, it generates far faster on a Mac than a dense model of similar quality. Qwen3-Coder-Next (80B total) doesn't fit 24 GB, and the dense Qwen3.6-27B would be several times slower.

**The catch is memory.** macOS lets the GPU use about 74% of RAM by default. On a 24 GB Mac that's roughly **17.7 GiB** for the model plus its context.

| Build | Size on disk | Fits a 24 GB Mac? |
| --- | --- | --- |
| 4-bit MLX | ~19.5 GB | No: over budget before any context |
| 3-bit MLX | ~15.2 GB | Barely: ~2 GB left for context |
| **Mixed-bit, ~2.6 bits/weight (used here)** | **~12.6 GB** | **Yes: ~5 GB left for context** |

The mixed-bit build is reported to match the standard 3-bit build's perplexity while being about 17% smaller. Expect some quality loss against the published full-precision scores.

Two things work in your favour:

- Only 1 in 4 of the model's layers keeps a full attention cache, so context grows memory more slowly than in a standard model.
- Claude runs in the cloud, so Claude Code costs your Mac almost no memory.

> **Don't overfill it.** GPU memory on a Mac is wired: if the model plus a growing context exceed the budget, macOS can't reclaim it and the machine can freeze mid-task. Keep delegated tasks small (step 7), run one Qwen task at a time (step 6), and leave the GPU limit at its default.

## 3. Prerequisites

| What | Requirement |
| --- | --- |
| Mac | Apple Silicon, 24 GB (M5 used here) |
| Free disk | ~15 GB for the model |
| Python | **3.12** for the MLX server (it needs 3.11 or 3.12; macOS's built-in 3.9 and 3.13+ won't work) |
| Node.js | 18 or later (for local-vibes); check with `node -v` |
| git | For local-vibes' change reports and for reviewing diffs |
| Claude access | A Claude subscription or an Anthropic API key, for Claude Code |
| A project with tests | The loop depends on commands that say pass or fail |

While Qwen is running, close memory-hungry apps (extra browser windows, Docker, heavy IDEs).

## 4. Serve Qwen3.6-35B-A3B with MLX

### Why mlx-openai-server

- `mlx_lm.server` doesn't detect the tool-call format of recent Qwen 3.5/3.6 models, so tool calls never reach local-vibes. The Qwen agent loop is useless without them.
- Ollama works on a Mac, but its standard 4-bit build of this model doesn't fit your GPU budget.

**[mlx-openai-server](https://github.com/cubist38/mlx-openai-server)** runs MLX models behind an OpenAI-compatible API and lets you name the tool-call and reasoning parsers.

### Install it with Python 3.12

The `python3` that ships with macOS is 3.9, and recent mlx-openai-server releases refuse 3.13 and newer. With the wrong version, pip says `Could not find a version that satisfies the requirement mlx-openai-server`. [uv](https://docs.astral.sh/uv/) fetches 3.12 for you:

```bash
brew install uv
uv venv --python 3.12 ~/.venvs/mlx
source ~/.venvs/mlx/bin/activate
uv pip install -U mlx-openai-server

python --version          # 3.12.x
mlx-openai-server --help  # prints usage
```

Without uv: `brew install python@3.12`, then `python3.12 -m venv ~/.venvs/mlx`, activate it, and `pip install -U mlx-openai-server`.

### Install the `qwen` helper

`qwen` starts and stops the server in the background, so you don't need a terminal open for it. It lives in this repository at `bin/qwen`. From the repo folder:

```bash
mkdir -p ~/.local/bin
cp bin/qwen ~/.local/bin/qwen
chmod +x ~/.local/bin/qwen
echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.zshrc && source ~/.zshrc
```

| Command | What it does |
| --- | --- |
| `qwen start` | Starts the server and waits until the model is loaded |
| `qwen status` | Shows whether it's running |
| `qwen logs` | Follows the server log |
| `qwen stop` | Stops it and frees the memory |

Under the hood it runs:

```bash
mlx-openai-server launch \
  --model-type lm \
  --model-path inductiveML/Qwen3.6-35B-A3B-evolved-mxbit \
  --served-model-name qwen3.6-35b-a3b \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3_moe
```

- The first start downloads about 12.6 GB from Hugging Face.
- `--served-model-name` gives the model a short, stable id. You'll give local-vibes the same string.
- `--tool-call-parser qwen3_coder` and `--reasoning-parser qwen3_moe` are the parsers the server's docs show for Qwen MoE coder models. Step 8 confirms tool calls actually work.
- The server listens on `http://127.0.0.1:8000/v1`.

**Alternative build:** [`ala-la/Qwen3.6-35B-A3B-CompQuant-MLX-3bit`](https://huggingface.co/ala-la/Qwen3.6-35B-A3B-CompQuant-MLX-3bit) is a text-only 3-bit build. Change `MODEL_PATH` at the top of `bin/qwen` (and your installed copy) to use it.

### Check it

```bash
qwen start
qwen status            # lists "qwen3.6-35b-a3b"

curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.6-35b-a3b","messages":[{"role":"user","content":"Reply with one word: ready"}]}'
```

Use `127.0.0.1`, not `localhost`: on macOS `localhost` can resolve to the IPv6 address `::1`, which the server may not listen on.

Open **Activity Monitor → Memory** while it runs. Memory Pressure should stay green or yellow.

## 5. Install Claude Code

Follow the [official setup guide](https://docs.claude.com/en/docs/claude-code/setup), then sign in:

```bash
claude          # first run walks you through signing in
claude --version
```

Claude Code runs on Claude as usual. local-vibes doesn't change how it signs in or which model it uses.

## 6. Connect Qwen to Claude Code with local-vibes

local-vibes isn't published on npm, so install it from GitHub. Its installer registers three removable pieces with Claude Code: the `delegate` MCP tool, a skill telling Claude when to use it, and a hook. It doesn't edit your `CLAUDE.md`.

```bash
git clone https://github.com/OpenSourceWTF/local-vibes.git ~/projects/local-vibes

LOCAL_VIBES_BASE_URL=http://127.0.0.1:8000/v1 \
LOCAL_VIBES_MODEL=qwen3.6-35b-a3b \
LOCAL_VIBES_MAX_CONCURRENCY=1 \
  ~/projects/local-vibes/scripts/install.sh
```

What the settings mean:

| Variable | Value here | Why |
| --- | --- | --- |
| `LOCAL_VIBES_BASE_URL` | `http://127.0.0.1:8000/v1` | Your MLX server (the default points at Ollama) |
| `LOCAL_VIBES_MODEL` | `qwen3.6-35b-a3b` | Must match `--served-model-name` |
| `LOCAL_VIBES_MAX_CONCURRENCY` | `1` | **Important on 24 GB.** The default runs up to 8 Qwen tasks at once; extra tasks now queue instead of exhausting memory |

Other settings you might tune later: `LOCAL_VIBES_MAX_ITERS` (default 25 model-tool round trips per task), `LOCAL_VIBES_BASH_TIMEOUT` (default 120 seconds per command, so raise it for slow test suites), `LOCAL_VIBES_ALLOW_BASH` (`0` disables shell commands) and `LOCAL_VIBES_TOOL_RESULT_CAP` (default 12,000 characters per tool result fed back to Qwen). To change any of them, run the uninstaller (`~/projects/local-vibes/scripts/uninstall.sh`), then the installer again with the new values.

Check the connection: start `claude` and type `/mcp`. `local-vibes` should be listed as connected.

> **Shell commands aren't sandboxed.** Qwen's file edits are confined to the working directory, but `run_bash` commands only have their working directory set and a timeout. They can still reach the network or other files on your Mac. Use this on projects you trust, and set `LOCAL_VIBES_ALLOW_BASH=0` if you want Qwen to only edit files.

## 7. Tell Claude how to delegate (CLAUDE.md)

local-vibes' skill tells Claude roughly when the `delegate` tool is useful. Your project's `CLAUDE.md` sets the rules for this workflow: small steps that fit Qwen's 16K context, a check for every step, and Claude reviewing everything.

Copy [`templates/CLAUDE.md`](templates/CLAUDE.md) to your project root (or add its contents to an existing `CLAUDE.md`). It contains:

```markdown
## Delegating to the local model

A local model (Qwen3.6-35B-A3B, 16K-token context, runs on this Mac) is available
through the `delegate` tool. Use it for implementation work; keep judgment for yourself.

When implementing a plan:
- Delegate one step at a time; never send several steps in one call.
- Each delegation must be self-contained: the exact files (at most 2), the change in
  2-4 concrete sentences, constraints (APIs to use, what not to touch), and the exact
  check command(s) that prove it's done. Qwen sees nothing of this conversation.
- Always pass working_dir as the project root.
- After each delegation, read the change report, look at the diff, and run the check
  yourself. Never trust the summary alone.
- If the result is wrong, re-delegate once with a corrected, more specific brief.
  If it fails again, do the step yourself.

Do these yourself instead of delegating:
- planning, design decisions, debugging without a clear repro
- changes spanning more than 2 files or needing broad codebase context
- final review of the whole change before declaring it done
```

## 8. Smoke test

With `qwen start` done, open Claude Code in an empty test folder:

```bash
mkdir -p ~/tmp/vibes-test && cd ~/tmp/vibes-test && git init
claude
```

Ask:

```text
Use the delegate tool to create hello.py that prints "hi", and have it run
`python3 hello.py` to check. Then show me the change report.
```

**This is the important check.** It passes if `hello.py` exists, prints `hi`, and the result shows a change report listing it.

If the delegation fails, or Qwen answers in prose without creating the file, the server isn't parsing tool calls. Check `qwen logs` and revisit the parser flags in step 4.

## 9. Run the planner-coder loop

### 9.1 Start

```bash
qwen start
cd ~/path/to/your-project
git status          # start from a clean tree so the diff shows only this task
claude
```

### 9.2 Plan (Claude)

Press **Shift+Tab** until the mode indicator shows plan mode, then describe the task:

```text
Add a --verbose flag to the CLI that logs each HTTP request.
Plan it so each step can be delegated to the local model (see CLAUDE.md):
at most 2 files per step, with a check command for each.
```

Claude explores the code and proposes a plan. If a step is vague ("refactor as needed") or has no check command, say so and ask for a revision. Approve when it's concrete.

### 9.3 Implement (Qwen, supervised by Claude)

```text
Implement the plan, delegating each step to the local model.
```

For each step, Claude:

1. writes a self-contained brief and calls `delegate`;
2. waits while Qwen reads, edits and runs the check (this takes longer than Claude would; it's running on your laptop);
3. reads the change report, inspects the diff and runs the check itself;
4. moves on, re-delegates with a better brief, or fixes the step itself.

Keep an eye on **Activity Monitor → Memory**. If pressure turns red, press **Esc** to interrupt Claude, then `qwen restart`.

### 9.4 Final review (Claude)

```text
Review the whole change against the plan. Run all the checks.
Fix anything wrong or missing.
```

Then look at `git diff` yourself and commit.

### 9.5 Measure it

Over 10 to 20 real tasks, note how often Claude had to redo a delegated step. If it's most of the time, ask for smaller steps or keep more work on Claude. If it's rare, try larger steps. Claude's own token use is the other number to watch: the point is that Qwen writes the bulk of the code for free.

## 10. Troubleshooting

| Symptom | Likely cause | Fix |
| --- | --- | --- |
| `/mcp` doesn't list `local-vibes`, or shows it failed | Installer didn't run, or Node is too old | Re-run `install.sh`; check `node -v` is 18+ and `claude` is on your PATH |
| `delegate` fails with a connection error | Qwen server not running | `qwen start`, then `qwen status` |
| Qwen describes the change instead of making it | Server isn't parsing tool calls | Check `--tool-call-parser` / `--reasoning-parser`; don't use `mlx_lm.server` for Qwen 3.6 |
| Delegations are very slow | Normal for a local model; worse with long thinking or big briefs | Keep briefs to one small step; make sure nothing else heavy is running |
| Delegated task stops before finishing | Hit `LOCAL_VIBES_MAX_ITERS` (25) | Split the step; or reinstall with a higher value |
| Tests time out inside a delegation | `LOCAL_VIBES_BASH_TIMEOUT` is 120 s | Reinstall with a higher value, or have Claude run slow checks itself |
| Mac freezes or apps get killed | Model plus context exceeded the GPU budget | Smaller steps, `MAX_CONCURRENCY=1`, close apps |
| Several delegations run at once and memory spikes | Concurrency left at the default 8 | Reinstall local-vibes with `LOCAL_VIBES_MAX_CONCURRENCY=1` |
| Claude never uses `delegate` | No instruction to | Add the `CLAUDE.md` section from step 7, or ask explicitly |
| `No matching distribution found for mlx-openai-server` | Virtual env uses Python 3.9 (macOS default) or 3.13+ | Recreate it with Python 3.12 (step 4) |
| `qwen: command not found` | `~/.local/bin` isn't on your PATH | Add `export PATH="$HOME/.local/bin:$PATH"` to `~/.zshrc`, open a new terminal |
| `qwen stop` says a server wasn't started by the script | It was started by hand in another terminal | Stop it there, or find it with `lsof -nP -iTCP:8000 -sTCP:LISTEN` |
| GPU out-of-memory errors at tiny working sets | A reported Metal driver bug on some M5 Macs with macOS 26.5 | Update macOS; report it to Apple |

**About raising the GPU memory limit:** `sudo sysctl iogpu.wired_limit_mb=<MB>` lets the GPU use more than the default ~74% of RAM. It resets on reboot. On a 24 GB Mac there's little to gain and a real risk of freezing the system, so this tutorial doesn't use it.

## 11. Routing rules cheat sheet

| Delegate to Qwen (local) | Keep on Claude (cloud) |
| --- | --- |
| Single-file edits with a clear spec | Changes touching more than 2 files |
| Boilerplate, tests, docstrings, renames | Planning, architecture and design decisions |
| Steps with a pass/fail check command | Debugging with no clear repro |
| Mechanical multi-file edits that are well specified | Final review of the whole change |
| Code that must not leave your machine | Anything that failed locally twice |
| Tasks that fit in 16K tokens of context | Anything needing a large slice of the codebase |

Rule of thumb from developers running this pattern: route on **risk** ("will this change state in ways that are hard to check?"), not on prompt size.

---

## Further reading

- [Claude Code documentation](https://docs.claude.com/en/docs/claude-code/overview)
- [local-vibes](https://github.com/OpenSourceWTF/local-vibes)
- [mlx-openai-server](https://github.com/cubist38/mlx-openai-server)
- [Qwen3.6-35B-A3B announcement and benchmarks](https://www.alibabacloud.com/blog/qwen3-6-35b-a3b-agentic-coding-power-now-open-to-all_603043)
- [Qwen3.6-35B-A3B mixed-bit MLX build](https://huggingface.co/inductiveML/Qwen3.6-35B-A3B-evolved-mxbit)
- [mlx-lm issue: Qwen 3.5/3.6 tool calls not detected by mlx_lm.server](https://github.com/ml-explore/mlx-lm/issues/1293)
- [5 Ollama and MLX settings to optimise for a local LLM on a Mac (Towards AI)](https://pub.towardsai.net/5-ollama-and-mlx-settings-to-optimise-for-a-local-llm-on-a-mac-in-2026-f3d4bbfdfb07)
- [How My Local Coding Agent Crashed My Mac (Medium)](https://medium.com/@michael.hannecke/how-my-local-coding-agent-crashed-my-mac-and-what-i-learned-about-mlx-memory-management-e0cbad01553c)
- [How I Taught Claude Code to Offload Grunt Work to a Local 4B Model (Towards AI)](https://pub.towardsai.net/how-i-taught-claude-code-to-offload-grunt-work-to-a-local-4b-model-3c6bb5d051bd)
