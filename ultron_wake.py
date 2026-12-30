"""Wake-name matching and protection against Ultron waking itself.

Pure text logic with no audio or model dependency, so it is fully unit-tested.

Speech recognition spells the name several ways ("Altron", "Ultran", "Al Tron",
"अल्ट्रॉन"). Accepting every spelling anywhere in a sentence would raise false
triggers, so the rules are:

  exact   the configured wake word, anywhere in the utterance      -> accepted
  lead    a known mis-hearing, as the FIRST word of the utterance  -> accepted
  loose   a known mis-hearing later in the sentence                -> the caller decides
                                                                      (Ultron accepts it only
                                                                      for document commands)
"""
from __future__ import annotations

import re

ULTRON = (r"(?:ultron|altron|ultran|ultraan|oltron|ultrone|ultrón|ul[\s-]?tron|al[\s-]?tron|all[\s-]tron|"
          r"अल्ट्रॉन|अल्ट्रोन|अल्ट्रन|अल्ट्रान|उल्ट्रॉन|अलट्रॉन)")
JARVIS = r"(?:jarvis|jarvish|jarwis|jarvice|जार्विस|जारविस)"
ANY_NAME = rf"(?:{ULTRON}|{JARVIS})"
LEAD = r"(?:(?:hey|hi|hello|ok|okay|yo|arre|are|suno|हे|सुनो|अरे)[\s,]+)?"
# Leading wake phrase, for removing the name from a request before it is interpreted.
PREFIX = re.compile(rf"^\s*{LEAD}{ANY_NAME}(?!\w)[\s,.:;!?।-]*", re.I)
_EDGE = r"(?<!\w){}(?!\w)"


def strip(text: str) -> str:
    """Remove a leading "Ultron," / "hey Altron" / "Jarvis" from a request."""
    return PREFIX.sub("", text.strip(), count=1).strip()


def _aliases(word: str) -> str | None:
    word = word.casefold()
    if word in ("ultron", "jarvis"):
        return ANY_NAME      # the assistant answers to both of its names and their mis-hearings
    return None              # a custom wake word is matched exactly


LUNA_HANDOFF = re.compile(r"\s*(?:ha|hey)\s*luna[,!.: -]+take\s*over[.!? ]*", re.I)

def luna_command(text):
    """Only a direct greeting at the start of speech wakes Luna."""
    if LUNA_HANDOFF.fullmatch(text or ""):
        return "take over"
    match = re.match(r"^\s*(?:hey[\s,!.:-]+luna|हे[\s,]+लूना)(?!\w)[\s,.:;!?।-]*",text or "",re.I)
    return text[match.end():].strip() if match else None


def find(text: str, word: str = "ultron", variants: bool = True):
    """Look for the wake name in recognised speech.

    Returns None, or (command, kind) where command is what was said after the name
    (possibly "") and kind is "exact", "lead" or "loose" as described above.

    variants=False is the strict behaviour of earlier versions: the other name
    (Jarvis) is ignored, and a mis-heard spelling is never more than "loose"."""
    text = (text or "").strip()
    word = (word or "ultron").strip().casefold()
    if not text or not word:
        return None
    after = lambda match: text[match.end():].lstrip(" ,.:;!?।-").strip()
    exact = re.search(_EDGE.format(re.escape(word)), text, re.I)
    if exact:
        return after(exact), "exact"
    aliases = _aliases(word)
    if not aliases:
        return None
    if not variants:
        aliases = ULTRON if word == "ultron" else JARVIS
    lead = re.match(rf"\s*{LEAD}{aliases}(?!\w)", text, re.I)
    if lead and variants:
        return after(lead), "lead"
    loose = re.search(_EDGE.format(aliases), text, re.I)
    if loose:
        return after(loose), "loose"
    return None


def _words(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", (text or "").casefold())


def is_echo(heard: str, spoken, threshold: float = 0.8) -> bool:
    """True when what the microphone heard is Ultron's own recent speech.

    `spoken` is the list of sentences Ultron said in the last few seconds. Three or
    more heard words count as an echo when nearly all of them were just spoken; one
    or two words only when they are a phrase Ultron said word for word."""
    heard_words = _words(heard)
    spoken_words = [w for sentence in spoken for w in _words(sentence)]
    if not heard_words or not spoken_words:
        return False
    if len(heard_words) < 3:
        joined, phrase = " " + " ".join(spoken_words) + " ", " " + " ".join(heard_words) + " "
        return phrase in joined
    pool: dict = {}
    for w in spoken_words:
        pool[w] = pool.get(w, 0) + 1
    hits = 0
    for w in heard_words:
        if pool.get(w, 0) > 0:
            pool[w] -= 1
            hits += 1
    return hits / len(heard_words) >= threshold
