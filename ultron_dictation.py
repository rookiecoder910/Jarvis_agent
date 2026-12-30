"""Narrow, literal document commands from the current user utterance."""
import re

NAMES = {
    "Notepad": r"(?:note|node)\s*pad|नोट\s*पैड",
    "Word": r"word|वर्ड",
    "Excel": r"excel|एक्सेल",
    "PowerPoint": r"power\s*point|पावर\s*पॉइंट",
}
APP = r"(?:(?:the|my|windows|microsoft|ms)\s+)*(?P<app>" + "|".join(NAMES.values()) + r")(?: app)?"
PREFIX = r"^(?:please |kindly )?(?:(?:can|could|will|would) you |i (?:want|need) you to )?(?:please )?"
WRITE = r"(?:write|type karo|type|enter|likh(?:o| do)?|लिखो|लिख दो|टाइप करो)(?=$|[\s,:])"
OPEN = r"(?:open|launch|start|खोलो|खोल दो|खोल के|खोलकर|खोल कर|khol(?:o| do| ke| kar|kar)?)"
JOIN = r"[\s,.:;-]*(?:(?:and|aur|और|फिर|phir|then|please)\s+)*"


def app_name(value):
    return next((name for name, pattern in NAMES.items() if re.fullmatch(pattern, value, re.I)), None)


def parse(text, followup=None):
    """Return (app, None) to open, (app, '') to clarify, or (app, literal)."""
    text = re.sub(PREFIX, "", text.strip(), flags=re.I)
    start = re.match(rf"{OPEN}\s+{APP}(?=$|[\s,.!?।])(?: for me)?", text, re.I)
    if not start:
        start = re.match(rf"{APP}\s+{OPEN}(?=$|[\s,.!?।])", text, re.I)
    if start:
        name = app_name(start["app"])
        rest = text[start.end():].lstrip(" ,:;-")
        if not rest.rstrip(" .!?।"):
            return name, None
        rest = re.sub("^" + JOIN, "", rest, flags=re.I)
        rest = re.sub(rf"^(?:when|once|after) (?:you )?(?:open(?:ed)? |opening )(?:{APP}|it)[, ]+", "", rest, flags=re.I)
        rest = re.sub(r"^(?:please |can you |could you |उसमें |usme |usmein )", "", rest, flags=re.I)
        match = re.fullmatch(rf"{WRITE}(?P<value>.*)", rest, re.I | re.S)
        if not match:
            return None
    else:
        match = (re.fullmatch(rf"{WRITE}\s+(?:(?:this(?: text)?|the following|exactly)\s+)?(?:in|into|on)\s+{APP}(?=$|[\s,:])(?P<value>.*)", text, re.I | re.S)
                 or re.fullmatch(rf"{WRITE}\s+(?P<value>.+?)\s+(?:in|into|on)\s+{APP}[?.!]*", text, re.I | re.S)
                 or re.fullmatch(rf"{APP}\s+(?:mein|me|में)\s+{WRITE}(?P<value>.*)", text, re.I | re.S))
        if match:
            name = app_name(match["app"])
        elif followup:
            name = followup
            match = re.fullmatch(rf"(?:now |and then |then |उसमें |usme )?{WRITE}(?P<value>.*)", text, re.I | re.S)
        if not match:
            return None
    value = match["value"].lstrip(" ,:").strip()
    value = re.sub(r"^(?:the following|this text|exactly)\s*[:,-]?\s+", "", value, flags=re.I)
    value = re.sub(r"^this\s*:\s*", "", value, flags=re.I)
    quoted = re.fullmatch(r'["“](.*)["”][?.!।]?', value, re.S)
    if quoted:
        value = quoted[1]
    elif value.casefold().strip(" .?!।") in ("", "something", "something for me", "this", "it", "that", "in it"):
        value = ""
    return name, value


def office_draft(name, text, cancel, create):
    """Write only to newly created Office objects. Never save or send."""
    if name not in ("Word", "Excel", "PowerPoint"):
        raise ValueError("Unknown document application")
    app = create(name + ".Application")
    app.Visible = True
    if cancel.is_set():
        return False
    if name == "Word":
        doc = app.Documents.Add()
        if cancel.is_set():
            return False
        doc.Range(0, 0).InsertBefore(text)
        return doc.Content.Text.rstrip("\r") == text
    if name == "Excel":
        book = app.Workbooks.Add()
        cell = book.Worksheets(1).Range("A1")
        cell.NumberFormat = "@"
        if cancel.is_set():
            return False
        cell.Value2 = text
        return not cell.HasFormula and cell.Value2 == text
    deck = app.Presentations.Add()
    slide = deck.Slides.Add(1, 12)  # ppLayoutBlank
    box = slide.Shapes.AddTextbox(1, 40, 60, deck.PageSetup.SlideWidth - 80, 120)
    if cancel.is_set():
        return False
    box.TextFrame.TextRange.Text = text
    return box.TextFrame.TextRange.Text == text


last_document = None   # the document object behind the most recent verified write


def take_last():
    """Hand the last written document to the caller once, for follow-up edits."""
    global last_document
    doc, last_document = last_document, None
    return doc


def write(name, text, actions, cancel):
    global last_document
    last_document = None
    if cancel.is_set():
        return False
    from ultron_editors import new_document
    doc = new_document(name, actions.app, cancel)
    if name == "Notepad":
        content = text
    elif name == "Excel":
        content = [[text]]
    elif name == "PowerPoint":
        content = [{"title": text, "bullets": []}]
    else:
        content = text
    if name == "Notepad" and (actions.cfg.get("automation") or {}).get("style") == "visible":
        verified = bool(doc.write(content, cancel, visible=True, expect=""))
    else:
        verified = bool(doc.write(content, cancel))
    if verified:
        last_document = doc
    return verified
