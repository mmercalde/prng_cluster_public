
# --- appended by s695a: the faults added to KILL_LIST.md part 2 ---
_T1 = "                sock.settimeout(timeout)\n"; _WR = "                    kwargs[\"suppress_ragged_eofs\"] = False\n"; _NF = "    if not finished:\n"
_VIA = "            data = reader_fn(size)\n        except (TimeoutError, socket.timeout):\n            if not capped:\n                raise\n            timed_out_capped = True\n"
_RIN = "            n = self._fp.readinto(buffer)\n        except (TimeoutError, socket.timeout):\n            del buffer\n            if not capped:\n                raise\n            timed_out_capped = True\n"
_up = lambda t: t.replace("timed_out_capped = True", "raise SendDeadlineExceeded()")
F += [("socket time limit 2 s too long, set in `_connect_with_timeout` (s684a GAP 1)", (_T1, _T1.replace("(timeout)", "(timeout + 2.0)"))),
 ("socket time limit raised by 2 s just before the handshake (s684a GAP 1)", (_WR, _WR + "                    args[0].settimeout(timeout_seconds + 2.0)\n")),
 ("no socket time limit, `None` set in `_connect_with_timeout` (s695a)", (_T1, _T1.replace("(timeout)", "(None)"))),
 ("no socket time limit, `None` set just before the handshake (s695a)", (_WR, _WR + "                    args[0].settimeout(None)\n")),
 ("lookup: joins the lookup thread for 2 s after the cut-off (s684a)", (_NF, _NF + "        lookup_thread.join(timeout=2.0)\n")),
 ("`_read_via` raises in the handler (s579a own a)", (_VIA, _up(_VIA))),
 ("buffered `readinto` raises in the handler (s579a own b)", (_RIN, _up(_RIN))),
 ("encoded backslash not refused (s579a own c)", ("    if step1_path != path:\n", "    if step1_path != path and '%5c' not in path.lower():\n")),
 ("only the first escape in a path is checked (s579a own d)", ("        step1_path = _robotparser_step1(path)\n    except ValueError:\n        return False\n    if step1_path != path:\n", "        _p = path[:path.find('%') + 3] if '%' in path else path\n        step1_path = _robotparser_step1(_p)\n    except ValueError:\n        return False\n    if step1_path != _p:\n"))]
