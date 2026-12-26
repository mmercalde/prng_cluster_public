#!/usr/bin/env python3
"""Put the late files of documents set 2 in place, fill the marks and the sums, print the number of paths.

    python3 -I add_late.py SET CHAT_TEXT CONVERSATIONS_TEXT RECORD_FOLDER --chat-size BYTES --chat-sha256 SUM

All four are full paths. The size and the sum of Beta's messages are given by hand; the sum of the conversations is
fixed below; the record is checked against its own SHA256SUMS and must have 380 files (its SHA256SUMS counted or not),
without the folder replayed_do_not_count, which is left out (s865a). SET is .../docs/drafts/docs_set2_s861a in the staging folder; the files go to their
landing paths under the folder that holds docs/. Everything is checked before anything is written.
"""
import argparse, hashlib, os, re, shutil, sys

SET_REL = "docs/drafts/docs_set2_s861a"
CHAT = "docs/exchange/from_beta/CHAT_BETA_MESSAGES_20261224.md"
PRACTICE = "docs/drafts/practice_run_20261225"
CONV = PRACTICE + "/CONVERSATIONS_20261225.md"
MARK = "<LEAD" + ":"
CHAT_MARK = MARK + " sha256 of the chat file>"
CONV_SHA = "52ceecdfe8387a0efd98a97c34ec13d56e65e72e54f0ecb23488f9795d1edc05"
REPLAYED = "replayed_do_not_count"
RECORD_COUNT = 380
RECORD_MARK = MARK + " the record files, one line each>"
MB = 1024 * 1024
NAME = re.compile(r"[A-Za-z0-9._-]+")
# Only shown, for a look before the landing: a cause of the restart named, or something private (the mirror is public).
LOOK = re.compile(r"power[ -]?(?:cut|outage|fail|glitch|loss|flicker)|house (?:power|generator)|generator (?:glitch|cut|swit)|outage|blackout|brown-?out|"
                  r"[\w.]+@[\w-]+\.[a-z]{2,}|(?:token|password|secret|api[_-]?key)[\"']?\s*[=:]", re.I)


def stop(why):
    sys.exit("STOP, nothing more is written: " + why)


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def files_under(top, leave_out=None):
    out = []
    for folder, dirs, names in os.walk(top, onerror=lambda e: stop(str(e))):
        if folder == top and leave_out in dirs:
            dirs.remove(leave_out)
        for n in dirs + names:
            p = os.path.join(folder, n)
            if not NAME.fullmatch(n):
                stop(f"a name holds a character that is not allowed: {p!r}")
            if os.path.islink(p) or not (os.path.isdir(p) or os.path.isfile(p)):
                stop(f"not an ordinary file or folder: {p}")
        out += [os.path.join(folder, n) for n in names]
    return sorted(out)


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def check_record(record, records):
    """The record against its own SHA256SUMS; the number of files."""
    sums, listed, left_out = f"{record}/SHA256SUMS", {}, 0
    if sums not in records:
        stop(f"no SHA256SUMS in {record}")
    for line in read(sums).splitlines():
        m = re.fullmatch(r"([0-9a-f]{64}) [ *](?:\./)?(.+)", line)
        if not m:
            stop(f"a line of the record's SHA256SUMS cannot be read: {line[:80]!r}")
        if m.group(2).startswith(REPLAYED + "/"):
            left_out += 1
        else:
            listed[f"{record}/{m.group(2)}"] = m.group(1)
    here = [p for p in records if p != sums]
    if set(here) != set(listed):
        stop(f"the record and its SHA256SUMS differ: {sorted(set(here) ^ set(listed))[:5]}")
    for p in here:
        if sha(p) != listed[p]:
            stop(f"not the sum in the record's SHA256SUMS: {p}")
    if RECORD_COUNT not in (len(records), len(here)):
        stop(f"the record has {len(here)} files and its SHA256SUMS, want {RECORD_COUNT}")
    print(f"record: {len(here)} files and SHA256SUMS, all sums right")
    if left_out:
        print(f"NOTE: its SHA256SUMS also names {left_out} files under {REPLAYED}, which do not land")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for name in ("set_dir", "chat", "conversations", "record"):
        ap.add_argument(name)
    ap.add_argument("--chat-size", type=int, required=True)
    ap.add_argument("--chat-sha256", required=True)
    a = ap.parse_args()
    args = [x.rstrip("/") for x in (a.set_dir, a.chat, a.conversations, a.record)]
    for x in args:
        if not x.startswith("/") or os.path.realpath(x) in ("/", os.path.realpath(os.path.expanduser("~"))):
            stop(f"not a full path, or / or the home folder itself: {x!r}")
    set_dir, chat, conv, record = args
    if not set_dir.endswith("/" + SET_REL) or not os.path.isdir(set_dir):
        stop(f"the folder of the set must be .../{SET_REL}")
    if not os.path.isdir(record) or os.path.islink(record):
        stop(f"no such record folder: {record}")
    root = set_dir[: -len(SET_REL) - 1]

    # what is copied, and its size
    plan = [(chat, CHAT), (conv, CONV)]
    records = files_under(record, REPLAYED)
    if not records:
        stop("the record folder is empty")
    plan += [(p, f"{PRACTICE}/record/{os.path.relpath(p, record)}") for p in records]
    for src, _ in plan:
        if not os.path.isfile(src) or os.path.islink(src):
            stop(f"not an ordinary file: {src}")
        if not NAME.fullmatch(os.path.basename(src)):
            stop(f"a name holds a character that is not allowed: {src!r}")
        if os.path.getsize(src) > MB:
            stop(f"larger than 1 MB: {src}")
        with open(src, "rb") as f:
            if MARK.encode() in f.read():
                stop(f"a mark is left in {src}")
    if os.path.getsize(chat) != a.chat_size or sha(chat) != a.chat_sha256.lower():
        stop(f"Beta's messages are not the file named: {os.path.getsize(chat)} bytes, sha256 {sha(chat)}")
    if sha(conv) != CONV_SHA:
        stop("the conversations are not the file this set was made with")
    check_record(record, records)
    if sum(os.path.getsize(p) for p in records) > 5 * MB:
        stop("the record is larger than 5 MB together")
    for rel in (CHAT, PRACTICE):
        if os.path.lexists(f"{root}/{rel}"):
            stop(f"already there: {root}/{rel}")

    # the marks, filled in memory first
    lines = "\n".join(f"new     {sha(s)}  {r}" for s, r in plan[2:])
    todo, paths, list_ = (f"{set_dir}/{n}" for n in ("todo_edit_docs2.py", "landing_paths.txt", "landing_list.txt"))
    new = {todo: read(todo), paths: read(paths)}
    for path, mark, value in ((todo, CHAT_MARK, sha(chat)), (paths, CHAT_MARK, sha(chat)),
                              (paths, RECORD_MARK, lines)):
        if new[path].count(mark) != 1:
            stop(f"this mark must stand once in {path}: {mark}")
        new[path] = new[path].replace(mark, value)
    landing = sorted(x.split()[-1] for x in new[paths].splitlines() if x.startswith(("new ", "modify ")))
    new[list_] = "\n".join(landing) + "\n"
    for p in files_under(set_dir):
        if os.path.basename(p) != "add_late.py" and MARK in new.get(p, read(p)):
            stop(f"a mark is left in {p}")

    # write
    for src, rel in plan:
        size = os.path.getsize(src)
        print(f"{size:8d}  {rel}")
        os.makedirs(os.path.dirname(f"{root}/{rel}"), exist_ok=True)
        shutil.copyfile(src, f"{root}/{rel}")
        if os.path.getsize(f"{root}/{rel}") != size or sha(f"{root}/{rel}") != sha(src):
            stop(f"the copy differs: {rel}")
    for path, text in new.items():
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
    sums = [p for p in files_under(set_dir) if p != f"{set_dir}/SHA256SUMS"]
    with open(f"{set_dir}/SHA256SUMS", "w", encoding="utf-8") as f:
        f.writelines(f"{sha(p)}  ./{os.path.relpath(p, set_dir)}\n" for p in sums)
    for src, rel in plan:
        with open(src, encoding="utf-8", errors="replace") as f:
            for n, line in enumerate(f, 1):
                if LOOK.search(line):
                    print(f"LOOK before landing: {rel}:{n}")
    print(f"paths: {len(landing)}")


if __name__ == "__main__":
    main()
