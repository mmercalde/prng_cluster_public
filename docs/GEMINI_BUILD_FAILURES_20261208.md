# Why the Gemini builds failed on 2026-12-08 (lead investigation, updated 19:22 PST)

## RESOLUTION FOUND (tested 19:05-19:22 on agy 1.5.27, test folder /tmp/agytest, nothing in the launcher changed yet)
| Test | Settings | Result |
|---|---|---|
| A | today's lockdown style, `echo` on the deny list | echo refused, Gemini continued, ls ran: an explicit DENY rule returns to the model |
| C | today's lockdown, `date` on neither list | run killed ("headless mode cannot prompt"): the root cause |
| E | catch-all regex deny with look-ahead | not supported, run killed |
| G | `toolPermission: "always-proceed"`, no hook | `date` simply ran: always-proceed alone opens the lockdown |
| F2 | always-proceed + PreToolUse hook answering `"block"` | hook called, answer ignored, `date` ran (the research's "block" is wrong for 1.5.27) |
| H | PreToolUse hook answering `"deny"` (agy's documented values: allow, deny, ask, force_ask), with today's lockdown (no always-proceed) and with always-proceed | `date` refused "Blocked by TFM policy", Gemini continued, ls ran, finished: WORKS |

Hook contract (from agy's own embedded docs, `strings ~/.local/bin/agy`, "### 1. `PreToolUse` Contract"): stdin JSON with `toolCall.name` (e.g. `run_command`) and `toolCall.args` (`CommandLine` for run_command), plus cwd, workspacePaths, artifactDirectoryPath; stdout JSON `{"decision": "allow|deny|ask|force_ask", "reason": "...", "permissionOverrides": [...], "overwrite": {...}}`. Hooks file used: `<workspace>/.agents/hooks.json` with `{"hooks": {"PreToolUse": [{"matcher": "*", "hooks": [{"type": "command", "command": "<script>", "timeout": 5000}]}]}}`.

Proposed launcher change (needs owner yes): keep the lockdown settings as they are (no always-proceed); add a fail-closed PreToolUse hook on the Gemini route that answers `deny` with a reason for any command or path the lockdown does not allow (same lists as GEMINI_ALLOWED_COMMANDS and the read/write paths), and `allow`/no-opinion otherwise. Result: an off-list action becomes a refusal Gemini can recover from instead of ending the run. Note: agy's binary was updated today at 16:56 (`~/.local/bin/agy` mtime).

## THE ISSUE (as posted 18:56)
Antigravity CLI `agy` 1.5.27, run headless by the api-agent launcher with a per-run `--settings` file. Any action that no allow rule covers is auto-denied by headless agy ("headless mode cannot prompt for") and the whole turn ends (`stop: error_cut_off`).

## Evidence (api-agent runs, result.json)
| Run | Ran before stop | Refused action |
|---|---|---|
| s155g | 4.7 min, B94 built | full-path venv python |
| s155h, s157x | 1 call | full-path venv python |
| s157t/u/v/w, s161v | 1 call | read_file outside allowed paths (lead's brief pointed there) |
| s157y | 1 call | `git check-ignore` (not allowed then) |
| s161w | 16 events | `git -C <path> status` |
| s161y | 20 commands | `node --check ...` |
| 12-07 g2v, g1w | 32 commands each | read_file of agy's own `~/.gemini/antigravity-cli/brain/.../output.txt` |
| 12-07 g3v, 12-08 s157z | success | none |

## Already changed (owner yes 17:58)
`~/claude-api-agents/bin/api-agent`, 2 lines, Gemini route only, not committed (backup `/tmp/api-agent.bak_20261208`): rule line in GEMINI_STANDING_LINE; `"git check-ignore"` allowed. Launcher tests 156 passed.

## Still open
`~/.gemini/.../brain/` scratch reads: with the hook, a refused read also becomes recoverable; allowing read of the brain subtree is a separate decision (the research says the parent deny on ~/.gemini wins over a narrower allow; untested).
