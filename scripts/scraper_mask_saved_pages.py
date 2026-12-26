#!/usr/bin/env python3
"""scripts/scraper_mask_saved_pages.py - one-time masking of saved web pages (M1 item 4, part B).

    python3 -I scripts/scraper_mask_saved_pages.py SOURCE_DIR NEW_TARGET_DIR NAME [NAME ...]
    python3 -I scripts/scraper_mask_saved_pages.py --addresses FETCH_LOG

For each named file: every digit of any script becomes `0`, also one written as an HTML entity or
as a \\u, \\x, octal or % escape, and every number word becomes `zero`: zero to nineteen,
twenty to ninety, hundred (`ten` only by itself or as a camelCase part, not in `often`). Invisible
characters are taken out and full-width letters made plain before the words are looked for. Text
packed as base64 becomes `base00,0`. A file is NOT WRITTEN when the word base64 (or atob) stands
where the packed text cannot be placed, when a long run of packed letters is left, when 8 or more
letters unpack as base64 to readable text with a number in it, or when a second look finds a number.
Packed text that can still pass, and is then called masked: base64 of under 8 letters; base64 of text
that is not plain ASCII (8 to 11 letters; as UTF-16 up to 30), of digits as raw bytes, of text with a
control character (to 16), with a letter glued in front (to 17), of only zeros, or packed twice (8);
base32 (up to 24 letters) and base85; a number word in hex (its digits become 0, its letters stay).
Prints the sha256 of this script once, then for each file name, sizes, `masked` or the reason, and
how many digits, number words and packed pieces were replaced (a 0 that stays 0 is not counted);
never a line of content. A file name with other characters than letters, digits, blank and . _ -
becomes page_NN, NN its place in the command, and is not printed. The target folder must not exist
yet; it also gets MADE_UP_PAGES.txt, which says that the copies are made up. Sources are only read;
no link is followed. --addresses prints the address column of a fetch log, without what follows a
`?`; a line of another form is only counted."""
import base64
import hashlib
import html
import os
import re
import stat
import sys
import unicodedata

PACKED = (b"\x1f\x8b", b"PK\x03\x04", b"BZh", b"\xfd7zXZ", b"\x28\xb5\x2f\xfd")
WORDS = "zero|one|two|three|four|five|six|seven|eight|nine"
MORE = ("eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|"
        "forty|fifty|sixty|seventy|(?<!w)eighty|ninety|hundred")                # not `weighty`
# `ten` stands in many ordinary words: only by itself, behind an escape, or as a camelCase part
TEN = (r"(?:(?<![A-Za-z])|(?<=\\[bfnrtv])|(?<=%[0-9A-Fa-f]{2})|(?<=\\x[0-9A-Fa-f]{2})|(?<=\\u[0-9A-Fa-f]{4}))"
       r"(?:[Tt]en(?=s?(?![a-z]))|TEN(?=S?(?![A-Za-z])))|(?<=[a-z])Ten(?=s?(?![a-z]))")
# ordinary words that hold a number word; kept only as a whole word or a camelCase part
SAFE = ("height|weight|freight|none|phone|telephone|smartphone|done|gone|zone|timezone|money|honey|"
        "clone|alone|tone|stone|milestone|anyone|everyone|someone|onerror|component|components|"
        "network|networks").split("|")
# (not after a backslash or a digit: `\none` and `\x0done` are a line end and "one")
KEEP = "|".join([rf"(?<![A-Za-z0-9\\])(?:{'|'.join(SAFE)})(?![a-z])",
                 rf"(?<![A-Z0-9\\])(?:{'|'.join(w.title() for w in SAFE)})(?![a-z])",
                 rf"(?<![A-Za-z0-9\\])(?:{'|'.join(w.upper() for w in SAFE)})(?![A-Za-z])"])
WORD_RE = re.compile(rf"({KEEP})|{TEN}|(?i:{MORE}|{WORDS})")
ESCAPE_RE = re.compile(r"&(?:amp;)*#(?:[xX](?P<hex>[0-9a-fA-F]{1,8})|(?P<dec>[0-9]{1,10}));?"
                       r"|(?P<u>\\u[dD][89abAB]..\\u[dD][c-fC-F]..|\\u[0-9a-fA-F]{4})"
                       r"|\\u\{(?P<brace>[0-9a-fA-F]{1,8})\}|\\x(?P<x>[0-9a-fA-F]{2})"
                       r"|(?P<pct>%[c-dC-D].(?:%[89abAB].)|%[eE].(?:%[89abAB].){2}|%[fF].(?:%[89abAB].){3}"
                       r"|%[0-9a-fA-F]{2})|\\(?P<oct>[0-3][0-7]{2}|[0-7]{1,2})")
NAMED_RE = re.compile(r"&(?:amp;)*([A-Za-z][A-Za-z0-9]{1,31};?)")
# Packed text. A digit may be a 0 here: masking can uncover the mark only in a second round. The
# text runs to the next quote, bracket or MIME boundary, whatever stands in it; rather too much
_END = r"[\"'`<>)]|\\+[\"'`]|&(?:amp;)*(?:quot|apos);|\r?\n--"
_COMMA = (r"(?:,|%(?:[20][50])*[20][cC]|&(?:amp;)*(?:\#0*(?:44|00)|\#[xX]0*[20][cC]|comma);?"
          r"|\\+u00[20][cC]|\\+x[20][cC])")
BASE64_RE = re.compile(rf"(?i:base)(?:64|00)\s*{_COMMA}\s*(?!{_END})[^\s\"'`<>)\\]"
                       rf"(?:[^\"'`<>)&\\\r\n]|(?!{_END})[&\\\r\n])*")
MIME_RE = re.compile(r"(?i)(content-transfer-encoding:[ \t]*)base(?:64|00)\s.*?(?=\r?\n--|\Z)", re.S)
HASH_RE = re.compile(r"sha(?:256|384|512|000)-[A-Za-z0-9+/_-]{20,}=*")      # integrity="sha384-..."
UNPLACED_RE = re.compile(r"(?i:base)(?:64|00)(?!,0)|atob")
RUN_RE = re.compile(r"[A-Za-z0-9+/_-]{12,}")
RUN8_RE = re.compile(r"[A-Za-z0-9+/_-]{6,}={0,2}")
PIECE_RE = re.compile(r"[A-Za-z0-9]{6,}={0,2}")
PART_RE = re.compile(r"[A-Z]?[a-z]+|[A-Z]+|[0-9]+")
# characters that are drawn as nothing, besides the whole class Cf
UNSEEN_RE = re.compile("[\u034f\u115f\u1160\u17b4\u17b5\u180b-\u180f\u2065\u3164\ufe00-\ufe0f\uffa0"
                       "\U000e0000-\U000e0fff]")
URL_RE = re.compile(r"https?://[A-Za-z0-9.-]+(?::[0-9]+)?(?:/[A-Za-z0-9._~/?=&%+:@-]*)?")


NOTE = "MADE_UP_PAGES.txt"


class Refused(Exception):
    """A fixed reason, never content."""


def is_number(c):
    """A digit or number sign; also a private or unknown character, which can be drawn as one."""
    return unicodedata.numeric(c, None) is not None or unicodedata.category(c) in ("Co", "Cn")


def plain(c):
    """What a character counts as: 0 for a number, nothing for an invisible one, the plain letters
    for another form of them (full-width, mathematical, a ligature); else the character."""
    if c.isascii():
        return "0" if c.isdigit() else c
    if unicodedata.category(c) == "Cf" or UNSEEN_RE.match(c):
        return ""
    if is_number(c):
        return "0"
    flat = unicodedata.normalize("NFKC", c)
    return flat if flat.isascii() and flat.isalpha() else c


def _named(m):
    """`&shy;` or `&sopf;`: replaced only when it is a number, an invisible character or a letter."""
    text = html.unescape("&" + m[1])
    c = plain(text[0])
    return m[0] if c == text[0] else c + text[1:]


def packed(run):
    """Large and small letters mixed as in base64, not as in words: under three characters for each
    part. A run of mostly digits is a drawn line (`l-10-10h38v-4H2`). Not a proof; a run that only
    looks packed costs a page, not a draw."""
    return len(run) < 3 * len(PART_RE.findall(run)) and run != run.lower() and run != run.upper() \
        and 2 * run.count("0") < len(run)


def _char(m):
    """The text an escape stands for, or None."""
    try:
        if m["u"]:
            text = bytes.fromhex(m["u"].replace("\\u", "")).decode("utf-16-be", "replace")
        elif m["pct"]:
            b = bytes.fromhex(m["pct"].replace("%", ""))
            text = b.decode("latin-1" if len(b) == 1 else "utf-8")
        else:
            h = m["hex"] or m["brace"] or m["x"]
            text = chr(int(h, 16) if h else int(m["oct"], 8) if m["oct"] else int(m["dec"]))
    except (ValueError, OverflowError):
        return None
    return text


def _unescape(m):
    """A number becomes 0 and a plain letter itself (so that a word is seen); the rest stays."""
    text = _char(m)
    if text is None:
        return m[0]
    c = plain(text) if len(text) == 1 else "?"
    return c if not c or c == "0" or c.isascii() and c.isalpha() else m[0]


def _marked(text, told=lambda new: new):
    text = HASH_RE.sub("sha000-0", text)
    text = MIME_RE.sub(told(lambda m: m[1] + "base00,0"), text)
    return BASE64_RE.sub(told(lambda m: "base00,0"), text)


def _once(text, done=None):
    done = [] if done is None else done        # one entry for each number replaced

    def told(new):
        def put(m):
            out = new(m)
            if out != m[0] and ("0" in out or out == "zero"):
                done.append(1)
            return out
        return put
    text = _marked(text, told)
    text = NAMED_RE.sub(told(_named), ESCAPE_RE.sub(told(_unescape), text))
    flat = [plain(c) for c in text]
    done += [1 for c, p in zip(text, flat) if p == "0" != c]
    return WORD_RE.sub(told(lambda m: m[1] or "zero"), "".join(flat))


def unpacks(run):
    """Base64 of 8 letters or more (the = signs count) that is plain readable text (ASCII) with a number in it. Other
    letters are not looked for: `difficult` would unpack to one."""
    if len(run) < 8:
        return False
    run = run.rstrip("=").replace("-", "+").replace("_", "/")
    run = run[:-1] if len(run) % 4 == 1 else run
    try:
        text = base64.b64decode(run + "=" * (-len(run) % 4)).decode("ascii")
    except ValueError:
        return False
    return all(c.isprintable() or c in "\t\r\n" for c in text) and _once(text) != text


def hides_a_number(text):
    """Looks at the page as it was, its escapes undone: masking a digit spoils the packed text."""
    for _ in range(20):
        before = text
        text = ESCAPE_RE.sub(lambda m: m[0] if _char(m) is None else _char(m), text)
        text = NAMED_RE.sub(lambda m: html.unescape("&" + m[1]), text)
        if text == before:
            break
    text = _marked("".join(c if c.isascii() else plain(c) for c in text))
    return any(unpacks(r) for m in RUN8_RE.finditer(text)
               for r in {m[0], *PIECE_RE.findall(m[0])})


def mask(raw):
    if raw.startswith(PACKED):
        raise Refused("compressed")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = None
    if text is None or any(ord(c) < 32 and c not in "\t\n\r\f" for c in text):
        raise Refused("not decodable")
    page, done = text, []
    for _ in range(20):                        # masking can uncover another escape
        text, before = _once(text, done), text
        if text == before:
            break
    if _once(text) != text or any(is_number(c) and c != "0" for c in text) \
            or any(m[1] is None and m[0] != "zero" for m in WORD_RE.finditer(text)):
        raise Refused("a digit or number word is left")
    if UNPLACED_RE.search(text):
        raise Refused("base64 or atob, and the packed text cannot be placed")
    if any(packed(m[0]) for m in RUN_RE.finditer(text)):
        raise Refused("a long run of packed letters is left")
    if hides_a_number(page):
        raise Refused("packed text with a number in it")
    return text.encode("utf-8"), len(done)


def read_plain(path, dir_fd=None):
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dir_fd)
    except OSError:
        raise Refused("cannot be read, or is a link") from None
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise Refused("not a plain file")
    with open(fd, "rb") as f:
        return f.read()


def folder(path):
    path = path.rstrip("/") or path[:1]        # the Tab key writes a last /
    if not os.path.isabs(path) or os.path.realpath(path) != path \
            or path in ("/", os.path.expanduser("~")):
        raise Refused("a folder must be a full path without links, not / and not the home folder")
    return path


def mask_files(source, target, names):
    source, target = folder(source), folder(target)
    if (target + "/").startswith(source + "/") or not os.path.isdir(source):
        raise Refused("the source is no folder, or the target lies inside it")
    try:
        os.mkdir(target, 0o700)
    except OSError:
        raise Refused("the target folder exists or cannot be made") from None
    src, dst = (os.open(p, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW) for p in (source, target))

    def write(name, data):
        with open(os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600,
                          dir_fd=dst), "wb") as f:
            f.write(data)
    with open(__file__, "rb") as f:
        own = hashlib.sha256(f.read()).hexdigest()
    write(NOTE, ("MADE-UP PAGES for tests. Every number in the pages of this folder was replaced; "
                 "they show no draw.\nWritten by scripts/scraper_mask_saved_pages.py, sha256 "
                 f"{own}\n").encode())
    print(f"script sha256 {own}")
    bad = 0
    for i, name in enumerate(names, 1):
        raw = out = b""
        safe = name
        if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9 ._-]*", name):
            # its place in the command, and the ending; a query in a name can hold a number
            end = re.search(r"\.(?:html?|json|js|xml|txt|mhtml?)\Z", name)
            safe = f"page_{i:02d}{end[0] if end else ''}"
        try:
            if "/" in name or name in ("", ".", ".."):
                raise Refused("not a file name")
            raw = read_plain(name, src)
            out, n = mask(raw)
            word = f"masked, {n} replaced"
            write(safe, out)
        except (Refused, OSError) as e:
            bad, out = bad + 1, b""
            word = f"NOT WRITTEN: {e}" if isinstance(e, Refused) else "WRITE FAILED"
        print(f"{safe}\t{len(raw)}\t{len(out)}\t{word}")
    os.close(src), os.close(dst)
    return 2 if bad else 0


def addresses(log):
    if os.path.realpath(os.path.dirname(log)) != os.path.abspath(os.path.dirname(log)):
        raise Refused("a folder above the log is a link")
    left_out = 0
    for line in read_plain(log).decode("utf-8", "replace").splitlines():
        urls = [x for x in line.split() if URL_RE.fullmatch(x)]
        if len(urls) == 1 and line.count("://") == 1:
            page, query, _ = urls[0].partition("?")    # a query can hold a number
            print(page + ("?..." if query else ""))
        elif line.strip():
            left_out += 1
    print(f"lines of another form, left out: {left_out}", file=sys.stderr)
    return 0


def main(argv):
    try:
        if len(argv) == 2 and argv[0] == "--addresses":
            return addresses(argv[1])
        if len(argv) < 3 or argv[0].startswith("-"):
            raise Refused("usage: SOURCE_DIR NEW_TARGET_DIR NAME [NAME ...] | --addresses FETCH_LOG")
        return mask_files(argv[0], argv[1], argv[2:])
    except Refused as e:
        print(f"REFUSED: {e}", file=sys.stderr)
    except Exception as e:                     # the type only: a message can hold content
        print(f"FAILED: {type(e).__name__}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
