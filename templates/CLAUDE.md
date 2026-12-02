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
