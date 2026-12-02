# SER8 web terminal (set up 2026-12-02)

Written by Claude (Team Alpha). What gives Claude a shell on SER8, how to use it, and how to undo it. All files are on SER8, outside the repo. Companion to `docs/VM101_HEADLESS_STARTUP_20261119.md`.

## What it is

SER8 now has the same web terminal VM101 has. A Claude chat session that controls Chrome on SER8 (Claude in Chrome extension) opens the terminal page, types commands into it, and reads the output by screenshot. That is a real `michael@SER8` shell, including USB and serial devices plugged into SER8.

Before this, a chat session could only click web pages in SER8's Chrome. It had no shell there. (Claude Code run directly in a SER8 terminal always had one; that is unchanged.)

## How to use it (for a Claude session)

1. Select the SER8 browser: deviceId `ccf1b0b0-8904-4982-933f-39d71d37fa77`. On 2026-12-02 it was listed as "Browser 1"; the name can change, the deviceId does not.
2. Open a new tab to `http://127.0.0.1:7681`.
3. Confirm the prompt says `michael@SER8` before doing anything. VM101's page says `zeus-ubuntu-vm`.
4. Click in the page, type commands, read output by screenshot. The page is a canvas: page-text extraction returns nothing.

VM101 is a different browser: deviceId `337d9ee9-34bf-4c11-b6a3-c487c96374e1`. Pick the browser by deviceId for the machine the work belongs on.

## What was installed (2026-12-02, by Michael on SER8)

| Item | Purpose |
|---|---|
| `ttyd`, `tmux` (apt) | The web terminal and the session it attaches to |
| `~/bin/claude_terminal_ser8.sh` | Starts `ttyd -W -p 7681 -i lo tmux new -A -s ser8 -c $HOME` with nohup, then opens Chrome on the page. Safe to re-run. Log: `/tmp/ttyd.log` |
| `~/Desktop/Claude-Terminal-SER8.desktop` | Desktop icon that runs the script |
| `sudo systemctl disable --now ttyd` | The apt package turns on its own system service, which takes port 7681 and shows a `SER8 login:` prompt. It was switched off so the script's terminal owns the port |

The page answers on 127.0.0.1 only, so only Chrome on SER8 itself can open it.

## Verified on 2026-12-02 (read-only checks through the terminal)

- Tab title `tmux new -A -s ser8 -c /home/michael (SER8)`, prompt `michael@SER8:~$`.
- User `michael` is in the `dialout` group: serial ports work without sudo.
- `/usr/bin/esptool` and `/home/michael/.local/bin/arduino-cli` are installed.
- Serial devices seen at 10:16 PST: `/dev/ttyACM0` (QinHeng USB Single Serial, 1a86:55d3) and `/dev/ttyUSB0` (QinHeng CH340, 1a86:7523). These change with what is plugged in.

## Limits

- Works only while Chrome on SER8 is open with the Claude extension connected.
- NOT automatic after a SER8 reboot: there is no start-up entry. Michael clicks the desktop icon or runs `~/bin/claude_terminal_ser8.sh`. UNVERIFIED: behaviour after a reboot has not been tested.
- Password prompts (sudo and the like) are Michael's to type. Claude does not enter passwords.
- VM101 cannot SSH to SER8 today: `ssh rser8` from VM101 returned "Host key verification failed" (2026-12-02 10:11 PST). Not changed.

## To undo

`pkill -x ttyd; tmux kill-session -t ser8; rm ~/bin/claude_terminal_ser8.sh ~/Desktop/Claude-Terminal-SER8.desktop`
Optionally `sudo apt remove ttyd`.
