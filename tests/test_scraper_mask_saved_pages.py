#!/usr/bin/env python3
"""Tests of scripts/scraper_mask_saved_pages.py. Every page is made up and lies in a temporary
folder of the test; no saved page and no fetch log of the project is read."""
import base64
import contextlib
import gzip
import hashlib
import html
import importlib.util
import io
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import unicodedata
import unittest
from pathlib import Path
from unittest import mock

sys.dont_write_bytecode = True
SCRIPT = Path(__file__).resolve().parents[1] / "scripts/scraper_mask_saved_pages.py"
OWN_SHA = hashlib.sha256(SCRIPT.read_bytes()).hexdigest()
_spec = importlib.util.spec_from_file_location("scraper_mask_saved_pages", SCRIPT)
K = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(K)

TABLE = """<!DOCTYPE html><html><head><meta charset="utf-8"></head><body>
<table class="draws" data-rows="2" title="Draw 731"><tr><th>Date</th><th>Result</th></tr>
<tr><td>March 4, 2030</td><td data-n="7-3-1">7 3 1</td></tr>
<tr><td>March 3, 2030</td><td>&#50;&#x39;&#0056</td></tr></table></body></html>"""
SCRIPTED = r"""<html><body><div id="app" style="height:40px;display:none"></div><script>
window.__STATE__ = {"draws":[{"d":"2030-03-04","n":"\u0037\u0033\x31","html":"\u003cb\u003e5"}]};
fetch("/api/v2/draw?number=4821&d=%32%30");</script></body></html>"""
FEED = json.dumps({"count": 2, "draws": [
    {"date": "2030-03-04", "session": "midday", "digits": [7, 3, 1], "say": "seven three one"},
    {"date": "2030-03-03", "session": "evening", "digits": ["2", "9", "8"], "say": "TWO Nine eight"}]})
WORDY = """<html><body><p class="ball-seven" aria-label="seven, three, one">Monday, the fourth of
March: Seven&nbsp;Three One</p><img alt="ballFive"><p>NINE two s&#101;ven</p></body></html>"""
PAGES = {"table.html": TABLE, "scripted.html": SCRIPTED, "feed.json": FEED, "wordy.html": WORDY}


def numbers_left(text):
    """An own look, not the script's: decode what a reader would decode, then search."""
    for _ in range(3):
        text = html.unescape(text)
        text = re.sub(r"\\u([0-9a-fA-F]{4})|\\x([0-9a-fA-F]{2})|%([0-9a-fA-F]{2})",
                      lambda m: chr(int(m[1] or m[2] or m[3], 16)), text)
    words = re.findall(r"(?i)\b(?:one|two|three|four|five|six|seven|eight|nine)\b", text)
    return [c for c in text if c != "0" and unicodedata.numeric(c, None) is not None] + words


class Base(unittest.TestCase):
    def setUp(self):
        def trip(*a, **k):
            raise AssertionError("socket call")
        for name in ("socket", "create_connection", "getaddrinfo"):
            p = mock.patch.object(socket, name, trip)
            p.start()
            self.addCleanup(p.stop)
        self.top = Path(os.path.realpath(tempfile.mkdtemp(prefix="mask_test_")))
        self.addCleanup(shutil.rmtree, self.top)
        self.src, self.dst = self.top / "saved", self.top / "masked"
        self.src.mkdir()

    def put(self, name, data):
        (self.src / name).write_bytes(data if isinstance(data, bytes) else data.encode())

    def run_it(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = K.main([str(a) for a in args])
        self.err = err.getvalue()
        first, _, rest = out.getvalue().partition("\n")
        if first == f"script sha256 {OWN_SHA}":                 # once, before the files
            return rc, rest
        self.assertNotIn("sha256", first)
        return rc, out.getvalue()

    def copies(self):
        """The copies; the file that says they are made up must be there too."""
        got = sorted(os.listdir(self.dst))
        got.remove("MADE_UP_PAGES.txt")
        return got

    def masked(self, text):
        return K.mask(text.encode())[0].decode()


class TestPages(Base):
    def test_the_four_kinds(self):
        for n, t in PAGES.items():
            self.put(n, t)
        before = {n: (self.src / n).read_bytes() for n in PAGES}
        rc, out = self.run_it(self.src, self.dst, *PAGES)
        self.assertEqual(rc, 0)
        self.assertEqual(self.copies(), sorted(PAGES))
        for n, t in PAGES.items():
            got = (self.dst / n).read_bytes()
            self.assertNotEqual(numbers_left(t), [], n)
            self.assertEqual(numbers_left(got.decode()), [], n)
            self.assertRegex(out, rf"(?m)^{re.escape(n)}\t{len(before[n])}\t{len(got)}\tmasked, [1-9][0-9]* replaced$")
            self.assertEqual((self.src / n).read_bytes(), before[n])
        self.assertEqual(len(out.splitlines()), 4)
        self.assertEqual(stat_mode(self.dst), 0o700)
        self.assertEqual({stat_mode(self.dst / n) for n in PAGES}, {0o600})

    def test_the_layout_stays(self):
        got = self.masked(TABLE)
        self.assertEqual(re.findall(r"<[^ >]+", got), re.findall(r"<[^ >]+", TABLE))
        self.assertIn('<table class="draws" data-rows="0" title="Draw 000">', got)
        self.assertIn("<td>March 0, 0000</td>", got)
        self.assertIn("<td>000</td>", got)              # the three entities
        got = self.masked(SCRIPTED)
        self.assertIn("height:00px;display:none", got)
        self.assertIn('"n":"000"', got)
        self.assertIn(r"\u000cb\u000e0", got)
        got = self.masked(FEED)
        self.assertIn('"digits": [0, 0, 0], "say": "zero zero zero"', got)
        self.assertIn('class="ball-zero" aria-label="zero, zero, zero"', self.masked(WORDY))


class TestNumbers(Base):
    def test_every_digit_of_every_script(self):
        every = [chr(i) for i in range(0x110000) if not 0xD800 <= i < 0xE000
                 and unicodedata.numeric(chr(i), None) is not None]
        self.assertGreater(len(every), 1700)
        self.assertEqual(self.masked("".join(every)), "0" * len(every))
        for c in every:                                 # and each escaped form of each of them
            n = ord(c)
            u16 = c.encode("utf-16-be").hex()
            js = "".join("\\u" + u16[i:i + 4] for i in range(0, len(u16), 4))
            pct = "".join(f"%{b:02X}" for b in c.encode())
            forms = [f"&#{n};", f"&#x{n:x};", f"&#X{n:06X};", f"&amp;#{n};", js, js.upper().replace("U", "u"),
                     f"\\u{{{n:x}}}", pct, pct.lower()] + ([f"\\x{n:02x}"] if n < 256 else [])
            for f in forms:
                self.assertEqual(self.masked(f"<{f}>"), "<0>", f)

    def test_unknown_and_private_characters(self):
        self.assertEqual(self.masked("a\ue001b\U000e1000c &#xe001; \\ue002"), "a0b0c 0 0")
        self.assertEqual(self.masked("%Bd-%b2-%C3%A9%BD"), "0-0-%C0%A00")   # one byte, old form

    def test_masking_that_makes_a_new_number(self):     # 1bc is a letter, 0bc a quarter
        self.assertEqual(self.masked("&#x1bc;"), "0")

    def test_words(self):
        for w in K.WORDS.split("|"):
            for t in (w, w.upper(), w.title(), f"ball{w}", f"ball_{w}s", f"is{w.title()}",
                      "".join(f"&#{ord(c)};" for c in w), "".join(f"\\u{ord(c):04x}" for c in w),
                      "".join(f"%{ord(c):02x}" for c in w), w[0] + f"&#x{ord(w[1]):x};" + w[2:]):
                got = self.masked(f'<a b="{t}">')
                self.assertIn("zero", got, t)
                self.assertNotRegex(got.lower(), "one|two|three|four|five|six|seven|eight|nine", t)
        self.assertEqual(self.masked("sevenone nineOneTWO"), "zerozero zerozerozero")

    def test_words_from_ten_up(self):
        """Read s852a, GAP 2: `thirty-one` came out as `thirty-zero`, eleven and twenty whole."""
        tens = "twenty thirty forty fifty sixty seventy eighty ninety".split()
        teens = ("ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen").split()
        for w in teens + tens + ["hundred"]:
            for t in (w, w.upper(), w.title(), f"ball_{w}", f"is{w.title()}", rf"\n{w}", f"%0a{w}", rf"\x0a{w}", rf"\u000a{w}",
                      f"&nbsp;{w}", "".join(f"&#{ord(c)};" for c in w), w[0] + "&shy;" + w[1:]):
                with self.subTest(t):
                    self.assertRegex(self.masked(f'<a b="{t}">'), r'\A<a b="[^"]*zero">\Z')
        for w in tens:
            self.assertEqual(self.masked(f"{w}-one {w}one {w.title()} Seven {w}s"), "zero-zero zerozero zero zero zeros")
        self.assertEqual(self.masked("<p>seven thirty-one</p>, seven hundred ten, tens"),
                         "<p>zero zero-zero</p>, zero zero zero, zeros")
        t = ("often tension Tennessee content CONTENT listen Attention written WRITTEN tent tenth Tenant extends "
             "contentEnd antenna hundertmark")
        self.assertEqual(self.masked(t), t)
        self.assertEqual(self.masked("weighty Weighty"), "wzeroy Wzeroy")      # as before

    def test_ordinary_words_stay(self):
        t = "height line-height maxHeight font-weight:none NONE iphone timeZone bonusComponent"
        self.assertEqual(self.masked(t), t.replace("iphone", "iphzero"))

    def test_an_ordinary_word_hides_no_number(self):
        for t in (r"\none", r"\tone", r"\x0done", r"\u000done", "%0done", r"\u00ADone", "redone",
                  "phoneone", "secondone"):
            with self.subTest(t):
                self.assertIn("zero", self.masked(t))

    def test_packed_data_in_a_page(self):
        self.assertEqual(self.masked('src="data:image/png;base64,MTIz+/AB\\/cd=" alt="x"'),
                         'src="data:image/png;base00,0" alt="x"')

    def test_each_marked_form_of_packed_text(self):
        """Attack l150a, B2: the mark in each form it was found in; nothing of the text is left."""
        b = base64.b64encode(b'{"draw":"7-3-1","date":"2030-03-04"}').decode()
        lines = "\n".join(re.findall(".{1,20}", b))
        for name, t in {
                "one piece": f";base64,{b}", "lines": f";base64,{lines}", "\\r\\n": f";base64,{lines}".replace("\n", "\r\n"),
                "first a line end": f";base64,\n{lines}", "blank": f";base64, {b}", "blanks inside": f";base64, {b[:9]} {b[9:]}",
                "large": f";BASE64,{b}", "mixed": f"; Base64 ,{b}", "%2C": f";base64%2C{b}", "%2c": f";base64%2c{b}",
                "&#10;": f";base64,{b[:20]}&#10;{b[20:]}", "&#10; first": f";base64,&#10;{b}", "&#43;": f";base64,AAAA&#43;{b}",
                "%2B": f";base64,AAAA%2B{b}", "comma as an entity": f";base64&#44;{b}", "&comma;": f";base64&comma;{b}",
                "hidden mark": f";b&#97;se&#54;4,{b}", "hidden mark, \\u": f";base\\u0036\\u0034\\u002c{b}",
                "invisible": f";base&shy;64,{b}", "slash": f";base64,AB\\/{b}"}.items():
            with self.subTest(name):
                got = self.masked(f'<img src="data:x/y{t}" alt="Result">')
                self.assertRegex(got, r'\A<img src="data:x/y; ?base00,0" alt="Result">\Z')
        got = self.masked(f"{{&quot;p&quot;:&quot;data:x;base64,{b}&quot;,&quot;name&quot;:1}}")
        self.assertEqual(got, "{&quot;p&quot;:&quot;data:x;base00,0&quot;,&quot;name&quot;:0}")
        got = self.masked(f"--b\r\nContent-Transfer-Encoding: base64\r\nX: y\r\n\r\n{lines}\r\n--b\r\nSubject: z\r\n")
        self.assertEqual(got, "--b\r\nContent-Transfer-Encoding: base00,0\r\n--b\r\nSubject: z\r\n")

    def test_packed_text_without_a_place_is_not_written(self):
        b = base64.b64encode(b'{"draw":"7-3-1"}').decode()
        word, run = "base64 or atob, and the packed text cannot be placed", "a long run of packed letters is left"
        for t, why in ((f'{{"encoding":"base64","body":"{b[:8]}"}}', word), ("x = atob('NzMx')", word),
                       ('"data:x;base64," + "NzMx"', word), ("Buffer.from(x, 'BASE64')", word),
                       ("fromBa&#115;e64(x)", word), (f'{{&quot;e&quot;:&quot;base64&quot;,&quot;b&quot;:&quot;{b[:8]}&quot;}}', word),
                       (f'{{"state":"{b}"}}', run), (f"<p>{b}</p>", run), (f'"{b[:12]}"', run)):
            with self.subTest(t):
                self.put("a.html", t)
                shutil.rmtree(self.dst, ignore_errors=True)
                rc, out = self.run_it(self.src, self.dst, "a.html")
                self.assertEqual((rc, out), (2, f"a.html\t{len(t)}\t0\tNOT WRITTEN: {why}\n"))
                self.assertEqual(self.copies(), [])

    def test_short_packed_text_with_a_number_is_not_written(self):
        """Beta R1, Q3: `ZHJhdzogNzMx` is "draw: 731"; it came out unchanged, called masked."""
        def b(t):
            return base64.b64encode(t.encode()).decode()
        self.assertEqual(b("draw: 731"), "ZHJhdzogNzMx")
        for t in ('{"data": "ZHJhdzogNzMx"}', f'"{b("7-3-1")}"', f'"{b("no 731")}"', f'"{b("73 1ab").rstrip("=")}"',
                  f"<p>{b('731 x 4')}</p>", f'"/page/{b("7, 3, 1 ")}/x"', f'"id-{b("n=731&")}"', f"x={b('day 4 731')}=y",
                  '"&#90;HJhdzogNzMx"', r'"\x5aHJhdzogNzMx"', '"%5AHJhdzogNzMx"', '"Ny0zLTE&#61;"', '"Ny0zLTE%3D"',
                  "ZHJh&shy;dzogNzMx", f'"{b("say seven")}"'):
            with self.subTest(t):
                with self.assertRaises(K.Refused):
                    K.mask(t.encode())
        self.put("page.json", '{"data": "ZHJhdzogNzMx"}')
        self.assertEqual(self.run_it(self.src, self.dst, "page.json"),
                         (2, "page.json\t24\t0\tNOT WRITTEN: packed text with a number in it\n"))
        for t in ("container content-type winning-numbers description Tuesday Wednesday September November "
                  "stylesheet javascript viewport bootstrap navigation", "20300304", "12345678", "getElementById"):
            self.masked(t)                                      # ordinary words and plain numbers pass

    def test_the_count_and_the_note(self):
        """Beta R1, Q3: how many were replaced, which script did it, and that the copies are made up."""
        t = '<p id="x">731 seven &#52; 0 zero <img src="data:x;base64,AAAA">'
        self.put("a.html", t)
        self.put("b.html", "<p>none</p>")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(K.main([str(self.src), str(self.dst), "a.html", "b.html"]), 0)
        n = len(self.masked(t))
        self.assertEqual(out.getvalue(), f"script sha256 {OWN_SHA}\na.html\t{len(t)}\t{n}\tmasked, 6 replaced\n"
                                         "b.html\t11\t11\tmasked, 0 replaced\n")
        note = (self.dst / "MADE_UP_PAGES.txt").read_text()
        self.assertTrue(note.startswith("MADE-UP PAGES"))
        self.assertIn(OWN_SHA, note)
        self.assertEqual((self.dst / "b.html").read_text(), "<p>none</p>")

    def test_ordinary_long_names_do_not_cost_a_page(self):
        for t in ("/static/images/lottery/numbers/current/index.html", "getElementsByClassName", "winning-numbers_table-Row",
                  '<path d="M12 2l-10-10h38.5v-40H21.8c3-3 1-7z"/>', "window.__INITIAL_STATE__", 'd="l-10-10h399v-40H218c328"', "XMLHttpRequestUpload",
                  "0f8fad5b-d9cb-469f-a165-70867728950e"):
            with self.subTest(t):
                self.assertEqual(re.sub("[0-9]", "0", t), self.masked(t))
        h = base64.b64encode(bytes(range(48))).decode()
        self.assertEqual(self.masked(f'integrity="sha384-{h}" x="y"'), 'integrity="sha000-0" x="y"')

    def test_words_with_invisible_or_other_letters(self):
        for t in ("se&shy;ven", "se&shyven", "se\u00adven", "se\u200bven", "se&#8203;ven", "se&ZeroWidthSpace;ven", "se&zwnj;ven",
                  r"se\u200bven", "s&#x200b;even", "se\u034fven", "se\ufe0fven", "se\ufeffven", "\uff53\uff45\uff56\uff45\uff4e",
                  "&sopf;&eopf;&vopf;&eopf;&nopf;", r"s\145ven", "\U0001d42c\U0001d41e\U0001d42f\U0001d41e\U0001d427", "se&amp;shy;ven"):
            with self.subTest(ascii(t)):
                self.assertEqual(self.masked(f"<p>{t}</p>"), "<p>zero</p>")
        self.assertEqual(self.masked("&half; &frac12; &nbsp;&eacute;&lt;&amp;&quot; \xe9"), "0 0 &nbsp;&eacute;&lt;&amp;&quot; \xe9")

    def test_a_second_look_guards_the_file(self):
        self.put("a.html", TABLE)
        with mock.patch.object(K, "_once", lambda t, done=None: t):
            rc, out = self.run_it(self.src, self.dst, "a.html")
        self.assertEqual((rc, self.copies()), (2, []))
        self.assertEqual(out, f"a.html\t{len(TABLE)}\t0\tNOT WRITTEN: a digit or number word is left\n")


class TestFiles(Base):
    def test_refused_by_name(self):
        self.put("p.gz", gzip.compress(TABLE.encode()))
        self.put("z.html", b"\x28\xb5\x2f\xfd123")
        self.put("latin.html", "caf\xe9 731".encode("latin-1"))
        self.put("wide.html", TABLE.encode("utf-16"))
        self.put("wide2.html", "a731".encode("utf-16-le"))
        self.put("good.html", TABLE)
        os.symlink(self.src / "good.html", self.src / "link.html")
        os.mkfifo(self.src / "pipe")
        (self.src / "dir").mkdir()
        names = {"p.gz": "compressed", "z.html": "compressed", "latin.html": "not decodable",
                 "wide.html": "not decodable", "wide2.html": "not decodable",
                 "link.html": "cannot be read, or is a link", "absent": "cannot be read, or is a link",
                 "pipe": "not a plain file", "dir": "not a plain file",
                 "../saved/good.html": "not a file name", "..": "not a file name", "": "not a file name",
                 "good.html": None}
        old = signal.signal(signal.SIGALRM, lambda *a: self.fail("the pipe is waited for"))
        signal.alarm(5)
        try:
            rc, out = self.run_it(self.src, self.dst, *names)
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old)
        self.assertEqual(rc, 2)
        shown = {"../saved/good.html": "page_10.html", "..": "page_11", "": "page_12"}
        for line, (n, why) in zip(out.splitlines(), names.items(), strict=True):
            self.assertTrue(line.startswith(shown.get(n, n) + "\t"), line)
            self.assertRegex(line, r"\tmasked, \d+ replaced\Z" if why is None else rf"\t0\tNOT WRITTEN: {why}\Z")
        self.assertEqual(self.copies(), ["good.html"])
        self.assertNotIn("731", out + self.err)

    def test_a_name_that_is_not_plain_gets_a_safe_one(self):
        """The old name is not printed (Beta R1, Q3: it can hold a value)."""
        names = ["a.html", "p.php?date=2030-03-04&draw=731", ".hidden.html", "x=7,3,1.JSON", "-n.json", "a%20b.html", "caf\xe9.html"]
        for n in names:
            self.put(n, TABLE)
        rc, out = self.run_it(self.src, self.dst, *names)
        self.assertEqual(rc, 0)
        safe = ["a.html", "page_02", "page_03.html", "page_04", "page_05.json", "page_06.html", "page_07.html"]
        self.assertEqual(self.copies(), safe)
        for line, s in zip(out.splitlines(), safe, strict=True):
            self.assertRegex(line, rf"\A{re.escape(s)}\t\d+\t\d+\tmasked, \d+ replaced\Z")
        for n in names[1:]:
            self.assertNotIn(ascii(n)[1:-1], out + self.err)
        self.assertEqual(sorted(os.listdir(self.src)), sorted(names))

    def test_a_last_slash_is_taken(self):
        self.put("a.html", TABLE)
        self.assertEqual(self.run_it(f"{self.src}/", f"{self.dst}/", "a.html")[0], 0)
        self.assertEqual(self.copies(), ["a.html"])
        self.assertEqual(self.run_it(f"{self.src}/", f"{self.src}/in/", "a.html"), (2, ""))
        self.assertEqual(self.run_it(f"{os.path.expanduser('~')}/", self.top / "n", "a.html"), (2, ""))

    def test_folders(self):
        self.put("a.html", TABLE)
        made = self.top / "made"
        made.mkdir()
        link = self.top / "link"
        os.symlink(self.src, link)
        for s, d in ((self.src, made), (self.src, self.src / "in"), (self.src, self.src), ("saved", self.dst),
                     (self.src, "masked"), (link, self.dst), (self.src, link / "x"), ("/", self.dst),
                     ("", self.dst), (self.src, ""), (self.top / "no", self.dst), (self.src, "/"),
                     (os.path.expanduser("~"), self.dst), (f"{self.src}/../saved", self.dst)):
            with self.subTest(s=str(s), d=str(d)):
                rc, out = self.run_it(s, d, "a.html")
                self.assertEqual((rc, out), (2, ""))
                self.assertIn("REFUSED", self.err)
        self.assertEqual(sorted(os.listdir(self.top)), ["link", "made", "saved"])
        self.assertEqual((os.listdir(made), os.listdir(self.src)), ([], ["a.html"]))

    def test_a_copy_is_never_written_over(self):
        self.put("a.html", TABLE)
        rc, out = self.run_it(self.src, self.dst, "a.html", "a.html")
        self.assertEqual(rc, 2)
        self.assertTrue(out.splitlines()[1].endswith("\t0\tWRITE FAILED"))
        self.assertEqual(numbers_left((self.dst / "a.html").read_text()), [])

    def test_a_fault_shows_no_content(self):
        self.put("a.html", TABLE)
        with mock.patch.object(K, "mask", side_effect=ValueError("731")):
            rc, out = self.run_it(self.src, self.dst, "a.html")
        self.assertEqual((rc, out, self.err), (2, "", "FAILED: ValueError\n"))

    def test_as_a_command(self):
        self.put("a.html", TABLE)
        p = subprocess.run([sys.executable, "-I", str(SCRIPT), str(self.src), str(self.dst), "a.html"],
                           capture_output=True, text=True, cwd=self.top)
        self.assertEqual((p.returncode, p.stderr), (0, ""))
        self.assertRegex(p.stdout, r"\Ascript sha256 [0-9a-f]{64}\na\.html\t\d+\t\d+\tmasked, \d+ replaced\n\Z")
        p = subprocess.run([sys.executable, "-I", str(SCRIPT), str(self.src)], capture_output=True, text=True)
        self.assertEqual((p.returncode, p.stdout), (2, ""))


class TestAddresses(Base):
    def test_only_the_address_column(self):
        log = self.top / "log.txt"
        log.write_text("2030-03-04T10:00:00Z 200 https://a.example/x/2030?y=1 48211 seven\n"
                       "https://b.example/\t200\n\n"
                       "200,https://c.example/p,731\n"                       # one glued column
                       "https://d.example/1 -> https://d.example/2\n"        # two addresses
                       "result 731 seven\n"
                       "url=https://e.example/ 731\n")
        rc, out = self.run_it("--addresses", log)
        # the path is needed for the settings; what follows the `?` can hold a value (N4)
        self.assertEqual((rc, out), (0, "https://a.example/x/2030?...\nhttps://b.example/\n"))
        self.assertEqual(self.err, "lines of another form, left out: 4\n")

    def test_a_link_is_not_followed(self):
        (self.top / "log.txt").write_text("https://a.example/ 200\n")
        os.symlink(self.top / "log.txt", self.top / "l")
        rc, out = self.run_it("--addresses", self.top / "l")
        self.assertEqual((rc, out), (2, ""))
        os.symlink(self.top, self.src / "above")                # nor one in a folder above it
        self.assertEqual(self.run_it("--addresses", self.src / "above/log.txt"), (2, ""))


def stat_mode(p):
    return os.stat(p).st_mode & 0o777


if __name__ == "__main__":
    unittest.main(verbosity=1)
