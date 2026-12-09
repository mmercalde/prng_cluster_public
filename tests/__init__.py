"""Marks tests/ as a regular package (s142a, row B110).

Without this file, tests/ is a namespace directory. The torch venv's site-packages holds a regular
package named `tests` (shipped by gruut-ipa), and a regular package wins over a namespace
directory, so `python3 -m unittest tests.<module>` from the repo root failed with ImportError.
With this file, the repo's tests/ (found first, via the current directory) wins.
"""
