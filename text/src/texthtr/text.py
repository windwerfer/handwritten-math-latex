"""Label normalisation to the 111-char alphabet (no extension): typographic -> ASCII, strip foreign accents."""
import unicodedata

_MAP = {"“": '"', "”": '"', "„": '"', "‟": '"', "«": '"', "»": '"', "‘": "'", "’": "'", "‚": "'", "´": "'", "`": "'",
        "…": "...", "‐": "-", "‑": "-", "‒": "-", "−": "-", " ": " ", " ": " ", " ": " ",
        "​": "", "⁠": "", "⁡": "", "‎": "", "‏": "", "﻿": "", "\t": " "}
_KEEP_UML = set("äöüÄÖÜ")


def map_text(t, alphabet_set):
    """Return mapped text, or None if chars outside the alphabet remain (caller skips the line)."""
    if not t:
        return None
    t = unicodedata.normalize("NFC", t)
    out = []
    for ch in t:
        if ch in alphabet_set:
            out.append(ch); continue
        if ch in _MAP:
            out.append(_MAP[ch]); continue
        d = unicodedata.normalize("NFD", ch)           # é -> e, ó -> o, š -> s (not ä/ö/ü: they are in the alphabet)
        base = "".join(c for c in d if not unicodedata.combining(c))
        if base and base != ch and all(c in alphabet_set for c in base):
            out.append(base); continue
        return None
    s = " ".join("".join(out).split())
    return s or None
