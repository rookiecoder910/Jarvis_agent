"""Tool-free arithmetic for Ultron. Never evaluate Python supplied by a model."""
import ast
import operator
import re
from decimal import Decimal, localcontext

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
_NUMBER = r"-?\d+(?:\.\d+)?"
_PREVIOUS = r"(?:(?:the|your|my) )?(?:(?:last|previous) )?(?:answer|result|total)|that|it"
_FORMAT = re.compile(
    r"[?.!,; ]+(?:(?:reply|respond|answer|return)(?: with)? (?:just |only )?(?:the )?"
    r"(?:digits|number|result|answer)(?: only)?|(?:digits|number|result|answer) only)[.! ]*$", re.I)


# Dollar delimiters are ambiguous. Only unwrap math-shaped pairs, never
# prices such as "$5 and $10" or the operands in "$20 - $5 = $15".
_MARKUP = re.compile(
    r"(?P<code>```.*?```|`[^`\n]+`)|(?P<price>\\\$)|"
    r"\$\$(?P<block>.+?)\$\$|\\\[(?P<bracket>.+?)\\\]|\\\((?P<paren>.+?)\\\)|"
    r"(?<![\w$])\$(?P<inline>(?:\\\$|[^$\\\n]|\\[^$\n])+?)\$(?=$|[\s.,;:!?)\]])|"
    r"(?P<bare>(?<![\\\w:])\\(?:[dt]?frac|sqrt|boxed|sin|cos|tan|int|sum|lim|prod|log|ln|"
    r"partial|times|cdot|div|pi|pm|approx|neq|leq|geq|alpha|beta|gamma|theta|infty)"
    r"(?![a-zA-Z])[^$\n`]*)", re.S)
_SYMBOLS = {
    "times": "×", "cdot": "×", "div": "÷", "pm": "±", "mp": "∓", "circ": "°",
    "le": "≤", "leq": "≤", "ge": "≥", "geq": "≥", "neq": "≠", "ne": "≠", "approx": "≈",
    "infty": "∞", "to": "→", "rightarrow": "→", "Rightarrow": "⇒", "partial": "∂",
    "int": "∫", "iint": "∬", "oint": "∮", "sum": "∑", "prod": "∏", "nabla": "∇",
    "left": "", "right": "", "limits": "", "displaystyle": "", "quad": " ", "qquad": " ",
    "ln": "ln", "log": "log", "exp": "exp", "lim": "lim", "ldots": "…", "dots": "…",
    "sin": "sin", "cos": "cos", "tan": "tan", "cot": "cot", "sec": "sec", "csc": "csc",
    "arcsin": "arcsin", "arccos": "arccos", "arctan": "arctan",
}
_GREEK = dict(zip("αβγδεζηθικλμνξοπρστυφχψω", "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon phi chi psi omega".split()))
_SYMBOLS.update({name: char for char, name in _GREEK.items()})
_SYMBOLS.update({name.title(): char.upper() for char, name in _GREEK.items()})
_SYMBOLS.update(varepsilon="ε", varphi="φ", vartheta="θ")
_SUP = dict(zip("0123456789+-=()inxy", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁱⁿˣʸ"))
_SUB = dict(zip("0123456789+-=()ijknxt", "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ᵢⱼₖₙₓₜ"))
_WRAPPERS = {"text", "textnormal", "mathrm", "mathbf", "mathit", "operatorname", "boxed", "mathbb"}
_FRACS = {"frac", "dfrac", "tfrac"}


def _group(value):
    return value if re.fullmatch(r"[\w.⁺⁻]+|√\(.+\)", value) else f"({value})"


def _plain_formula(body):
    r"""Consume TeX arguments as groups or single tokens, including compact forms like \frac13."""
    tokens = re.findall(r"\\[a-zA-Z]+|\\.|.", body, re.S)
    pos = 0

    def peek():
        return tokens[pos] if pos < len(tokens) else ""

    def spaces():
        nonlocal pos
        while peek().isspace():
            pos += 1

    def argument(depth):
        nonlocal pos
        spaces()
        if depth > 48 or not peek():
            raise ValueError
        token = tokens[pos]
        pos += 1
        if token == "{":
            return sequence(depth + 1, "}")
        if token in ("_", "^"):
            value = argument(depth + 1)
            if value == "°":
                return value
            table = _SUP if token == "^" else _SUB
            if value and all(c in table for c in value):
                return "".join(table[c] for c in value)
            return f"{token}({value})"
        if not token.startswith("\\"):
            return token
        name = token[1:]
        if name in _FRACS:
            a, b = argument(depth + 1), argument(depth + 1)
            denominator = f"({b})" if re.match(r"\d+[a-zA-Z]", b) else _group(b)
            return f"{_group(a)} ÷ {denominator}"
        if name == "sqrt":
            spaces()
            root = "√"
            if peek() == "[":
                pos += 1
                index = sequence(depth + 1, "]")
                root = {"2": "√", "3": "∛"}.get(index, f"root[{index}]")
            return root + "(" + argument(depth + 1) + ")"
        if name in _WRAPPERS:
            return argument(depth + 1)
        if name in (",", ";", ":", "!", " ", "\\"):
            return " "
        if name in ("%", "$", "{", "}", "_"):
            return name
        if name in _FUNCTIONS and pos > 1 and tokens[pos - 2] == "}":
            return " " + name
        return _SYMBOLS.get(name, name + " ")

    def sequence(depth, end=""):
        nonlocal pos
        out = []
        while peek() and peek() != end:
            if peek().isspace():
                spaces()
                if peek() not in ("_", "^"):
                    out.append(" ")
            else:
                out.append(argument(depth))
        if end:
            if not peek():
                raise ValueError
            pos += 1
        return "".join(out).strip()

    try:
        formula = sequence(0)
    except ValueError:
        return body  # Preserve malformed or over-nested input instead of losing terms.
    formula = re.sub(r"lim_\(([^()]*)\)\s*", r"lim(\1) ", formula)
    formula = re.sub(r"([∫∬∮∑∏][₀-₉₊₋₌ᵢⱼₖₙₓₜ]*)\^\(∞\)", r"\1∞", formula)
    if "∫" in formula:
        formula = re.sub(r"(?<=[\w)])d([a-z])\b", r" d\1", formula)
    formula = re.sub(r"([∫∑∏])([⁰¹²³⁴⁵⁶⁷⁸⁹ⁿ]+)([₀-₉₊₋₌ᵢⱼₖₙₓₜ]+)", r"\1\3\2", formula)
    formula = re.sub(r"\bd ÷ d([a-z])\b", r"d/d\1", formula)
    formula = re.sub(r"∂ ÷ ∂([a-z])", r"∂/∂\1", formula)
    formula = re.sub(r"([∫∬∮∑∏][₀-₉₊₋₌ᵢⱼₖₙₓₜ⁰-⁹¹²³ⁿ]*)\s*(?=[a-zA-Z(])", r"\1 ", formula)
    formula = re.sub(r"\s*([=+×÷≤≥≈≠→±⇒])\s*", r" \1 ", formula.replace("*", "×"))
    formula = re.sub(r"(?<=[\w)])\s*-\s*(?=[\w(])", " − ", formula)
    return " ".join(formula.split())


def display_math(text):
    def replace(m):
        if m["code"]:
            return m[0]
        if m["price"]:
            return "$"
        body = m[m.lastgroup].strip()
        if m["inline"] and (not body or body[-1] in "+-*/=×÷,–—" or
                            re.search(r"\b[A-Za-z]{2,}\b", body) and "\\" not in body):
            return m[0]
        return _plain_formula(body)
    return _MARKUP.sub(replace, text)


_ONLY = re.compile(
    r"\b(?:(?:reply|respond|answer|return|output|give me)(?: with)? (?:only |just )?(?:the )?"
    r"|(?:just|only) (?:the )?|(?=(?:amount|digits|numbers?|yes or no) only\b))"
    r"(?P<kind>amount|digits|numbers?|yes or no)(?: only)?[.!\s]*$", re.I)
_MONEY = re.compile(r"(?<!\w)(-?)\s*([$₹€£])\s*(-?\d[\d,]*(?:\.\d+)?)")
_NUMERIC = re.compile(r"(?<![\w.])[-−]?\d+(?:,\d{3})*(?:\.\d+)?(?!\w)")


def reply_kind(prompt):
    match = _ONLY.search(prompt)
    return match["kind"].lower() if match else None


def _currency(prompt):
    return set(re.findall(r"[$₹€£](?=\s*[-−]?\d)", prompt))


def _amount(number, prompt):
    currencies = _currency(prompt)
    if len(currencies) != 1:
        return number
    sign = "-" if number.startswith(("-", "−")) else ""
    value = number.lstrip("-−")
    if re.search(r"[$₹€£]\s*\d[\d,]*\.\d\d\b", prompt):
        whole, _, fraction = value.partition(".")
        value = whole + "." + fraction.ljust(2, "0")
    return sign + next(iter(currencies)) + value


def format_reply(prompt, reply):
    """Apply a requested short format only when the answer is unambiguous."""
    kind = reply_kind(prompt)
    if not kind:
        return reply
    text = reply.strip().replace("**", "").strip(" \n`")
    if kind == "yes or no":
        first = re.match(r"(yes|no)\b", text, re.I)
        return first[1] if first else reply
    # A calculation may include operands. Only consider the final equality.
    result = text.rsplit("=", 1)[-1].strip()
    if kind == "amount":
        amounts = _MONEY.findall(result)
        if len(amounts) == 1:
            sign, symbol, value = amounts[0]
            return sign + symbol + value.rstrip(",")
    numbers = _NUMERIC.findall(result)
    if kind == "numbers" and numbers and re.fullmatch(r"(?:[^\d]*:\s*)?[-−\d.,\s]+", result):
        return ", ".join(numbers)
    if len(numbers) != 1 or re.search(r"[/÷×^]|(?:\d|\))\s*[+−-]\s*\d", result):
        return reply
    value = numbers[0].replace("−", "-")
    return _amount(value, prompt) if kind == "amount" else value.replace(",", "")


class MathStream:
    """Release prose immediately. Hold a possible formula until its closing token."""
    def __init__(self, prompt=""):
        self.prompt = prompt if reply_kind(prompt) else None
        self.pending = ""

    def feed(self, chunk):
        if self.prompt:
            # A spoken prefix cannot be taken back if the user asked for just the amount.
            self.pending += chunk
            return ""
        if not self.pending:
            start = re.search(r"[$\\`]", chunk)
            if not start:
                return chunk
            prefix, chunk = chunk[:start.start()], chunk[start.start():]
        else:
            prefix = ""
        self.pending += chunk
        # Wait for one more character after a possible closing dollar.
        # In "$5, $10" the second dollar opens a price, not a closing delimiter.
        while self.pending:
            match = _MARKUP.match(self.pending)
            if not match or (match.lastgroup in ("inline", "bare") and match.end() == len(self.pending)):
                break
            if match.lastgroup == "code" and match[0] == "``":
                break
            prefix += display_math(match[0])
            self.pending = self.pending[match.end():]
            start = re.search(r"[$\\`]", self.pending)
            if not start:
                return prefix + self.flush()
            prefix += self.pending[:start.start()]
            self.pending = self.pending[start.start():]
        return prefix

    def flush(self):
        text, self.pending = self.pending, ""
        rendered = display_math(text)
        return format_reply(self.prompt, rendered) if self.prompt else rendered


def spoken_math(text):
    # Keep dates and paths out of the arithmetic operator rules.
    parts = re.split(r"(\b\d{1,4}[-/]\d{1,2}[-/]\d{1,4}\b|https?://\S+)", display_math(text))
    return "".join(part if i % 2 else _speak_expression(part) for i, part in enumerate(parts)).strip()


_FUNCTIONS = {
    "sin": "sine", "cos": "cosine", "tan": "tangent", "cot": "cotangent",
    "sec": "secant", "csc": "cosecant", "arcsin": "inverse sine", "arccos": "inverse cosine",
    "arctan": "inverse tangent", "ln": "natural log", "log": "log", "exp": "exponential",
}
_READ_SCRIPT = str.maketrans({glyph: c for table in (_SUB, _SUP) for c, glyph in table.items()})
_LOWER = "".join(_SUB.values())
_UPPER = "".join(_SUP.values())
_BOUND = re.compile(rf"([∫∬∮∑∏])([{_LOWER}]+|_\([^()]*\))?([{_UPPER}∞]+|\^\([^()]*\))?")
_OPERATORS = {"∫": "integral", "∬": "double integral", "∮": "contour integral", "∑": "sum", "∏": "product"}


def _read_bound(match):
    name, low, high = match.groups()
    def read(value):
        if value.startswith(("_(", "^(")):
            value = value[2:-1]
        return value.translate(_READ_SCRIPT).replace("=", " equals ").replace("-", "negative ")
    phrase = _OPERATORS[name]
    if low:
        phrase += " from " + read(low)
    if high:
        phrase += " to " + read(high)
    return " " + phrase + " of "


def _read_power(match):
    exponent = match[0].translate(_READ_SCRIPT)
    return {"2": " squared", "3": " cubed"}.get(exponent, " to the power of " + exponent.replace("-", "negative "))


def _speak_expression(text):
    if "∫" in text or "∮" in text or "∬" in text:
        text = re.sub(r"\s*d\s*([a-zθ])(?=\s*(?:[=.,;)]|$))", r" with respect to \1", text)
    text = _BOUND.sub(_read_bound, text)
    text = re.sub(r"(?<=\w)\^([23])(?!\d)", lambda m: "²" if m[1] == "2" else "³", text)
    text = re.sub(r"(?<![\w)])−(?=\d)", "negative ", text)
    text = re.sub(r"\blim\(([^()]+)\)", r"the limit as \1 of ", text)
    text = re.sub(rf"\blim\s*([{_LOWER}]+)\s*→\s*([{_LOWER}∞]+)",
                  lambda m: f"the limit as {m[1].translate(_READ_SCRIPT)} approaches {m[2].translate(_READ_SCRIPT)} of ", text)
    text = re.sub(r"\bd\s*[/÷]\s*d([a-z])\b", r"the derivative with respect to \1 of ", text)
    text = re.sub(r"∂\s*[/÷]\s*∂([a-z])", r"the partial derivative with respect to \1 of ", text)
    text = re.sub(rf"\blog([{_LOWER}]+)", lambda m: "log base " + m[1].translate(_READ_SCRIPT) + " of ", text)
    text = re.sub(r"\b(" + "|".join(_FUNCTIONS) + r")(?=\s*\(|\s+[a-zA-Z0-9α-ω]\b|[²³])",
                  lambda m: _FUNCTIONS[m[1]] + ("" if text[m.end():m.end()+1] in ("²", "³") else " of "), text)
    text = re.sub(r"([√∛])\s*(\d+(?:\.\d+)?|[a-z]\b)", r"\1(\2)", text)
    text = re.sub(r"([√∛])\(", lambda m: (" square root of (" if m[1] == "√" else " cube root of ("), text)
    text = re.sub(r"root\[(\d+)\]\(", r" root of order \1 of (", text)
    text = re.sub(rf"[{_UPPER}]+", _read_power, text)
    text = re.sub(rf"[{_LOWER}]+", lambda m: " sub " + m[0].translate(_READ_SCRIPT), text)
    text = re.sub(r"\^\(([^()]*)\)", r" to the power of \1", text)
    text = re.sub(r"_\(([^()]*)\)", r" sub \1", text)
    text = re.sub(r"(?<=\w)\^(\d+)", r" to the power of \1", text)
    text = re.sub(r"\(([\w.°]+(?: squared| cubed)?)\)", r" \1 ", text)
    text = re.sub(r"\b(sine|cosine|tangent) (squared|cubed)\s+", r"\1 \2 of ", text)
    if re.search(r"[=∫∑√²³]|squared|cubed", text):
        text = re.sub(r"(?<=\d)(?=[a-z]\b)", " ", text)
        text = re.sub(r"(?<=\b[a-z])\(([^()]*[+−-][^()]*)\)", r" times the quantity \1 ", text)
        text = re.sub(r"(?<!\w)[−-](?=[a-z]\b)", "negative ", text)
    text = re.sub(r"\s*(→|∞|±|°|∇|∂|⇒)\s*", lambda m: " " + {
        "→": "approaches", "∞": "infinity", "±": "plus or minus", "°": "degrees",
        "∇": "nabla", "∂": "partial", "⇒": "implies"}[m[1]] + " ", text)
    text = re.sub(r"[α-ωΑ-Ω]", lambda m: " " + _GREEK.get(m[0].lower(), m[0]) + " ", text)
    text = re.sub(r"\(([^()]*\b(?:sine|cosine|tangent|times the quantity)\b[^()]*)\)",
                  lambda m: " " + m[1].strip() + " ", text)
    text = re.sub(r"\s*([=×÷−])\s*", lambda m: " " + {
        "=": "equals", "×": "times", "÷": "divided by", "−": "minus"}[m[1]] + " ", text)
    text = re.sub(r"\s+\+\s+", " plus ", text)
    ops = {"+": "plus", "-": "minus", "−": "minus", "*": "times", "×": "times",
           "/": "divided by", "÷": "divided by", "=": "equals", "≈": "approximately equals",
           "≤": "is less than or equal to", "≥": "is greater than or equal to", "≠": "does not equal"}
    text = re.sub(r"(?:(?<=[\d)])|(?<=\b[A-Za-z])|(?<=squared)|(?<=cubed))"
                  r"\s*([+−×÷=≈≤≥≠*/-])\s*(?=[(−\d$₹€£-]|[A-Za-z]\b)",
                  lambda m: " " + ops[m[1]] + " ", text)
    text = re.sub(r"(?<![\w.])[−-](?=\d)", "negative ", text)
    return re.sub(r"\s+", " ", text)


def evaluate(expression):
    """Bound size and syntax before parsing. Preserve decimal literals exactly."""
    if not re.fullmatch(r"[0-9.()+*/ \-]{1,180}", expression) or not re.search(r"\d", expression):
        return None
    if "**" in expression or "//" in expression or re.search(r"\d{19}", expression):
        return None

    def value(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return Decimal(ast.get_source_segment(expression, node))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            return -value(node.operand) if isinstance(node.op, ast.USub) else value(node.operand)
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](value(node.left), value(node.right))
        raise ValueError

    try:
        with localcontext() as ctx:
            ctx.prec = 50
            result = value(ast.parse(expression, mode="eval").body)
            if result and abs(result.adjusted()) > 45:
                return None
            if result == result.to_integral_value():
                return str(int(result))
            return format(result, ".15g")
    except (SyntaxError, ValueError, ArithmeticError):
        return None


def calculate(text, history):
    """Resolve a reference only against the immediately preceding numeric reply."""
    if len(text) > 400 or not re.search(r"\d", text):
        return None
    s = _FORMAT.sub("", text.lower()).strip().rstrip("?.! ")
    if reply_kind(text) == "amount" and len(_currency(text)) == 1:
        s = _ONLY.sub("", s).rstrip("?.! ")
        s = re.sub(r"[$₹€£](?=\s*\d)", "", s)
        balance = re.fullmatch(
            r"i (?:have|had|start with|started with) (\d+(?:\.\d+)?) (?:and |then )?(?:i )?"
            r"(spend|spent|pay|paid|receive|received|earn|earned) (\d+(?:\.\d+)?)"
            r"[.?, ]+how much (?:money )?(?:is left|do i have left|remains)", s)
        if balance:
            op = "-" if balance[2] in ("spend", "spent", "pay", "paid") else "+"
            s = balance[1] + op + balance[3]
    s = re.sub(r"^(?:please )?(?:what is|what's|calculate|compute|evaluate|solve) ", "", s)
    s = re.sub(r"^(?:now|then|next)[, ]+(?:please )?", "", s)
    s = s.replace("×", "*").replace("÷", "/").replace("−", "-")
    s = re.sub(r"\b(?:times|multiplied by)\b", "*", s)
    s = re.sub(r"\bdivided by\b", "/", s)
    s = re.sub(r"\bplus\b", "+", s)
    s = re.sub(r"\bminus\b", "-", s)
    operand = rf"({_NUMBER}|{_PREVIOUS})"
    for verb, symbol, link in (("subtract", "-", "from"), ("add", "+", "to"),
                               ("multiply", "*", "by"), ("divide", "/", "by")):
        m = re.fullmatch(rf"{verb} {operand} {link} {operand}", s)
        if m:
            a, b = m.groups()
            s = f"{b} {symbol} {a}" if verb == "subtract" else f"{a} {symbol} {b}"
            break
    if not re.search(r"[+*/-]", s):
        return None
    if re.search(rf"\b(?:{_PREVIOUS})\b", s):
        last = history[-1] if history else {}
        number = last.get("content", "").strip()
        if last.get("role") != "assistant" or not re.fullmatch(_NUMBER, number):
            return None
        s = re.sub(rf"\b(?:{_PREVIOUS})\b", number, s)
    if len(re.findall(r"\d+(?:\.\d+)?", s)) < 2 or re.fullmatch(r"\d{4}-\d\d?-\d\d?", s):
        return None
    result = evaluate(s)
    return format_reply(text, result) if result is not None else None


def word_problem(text):
    """Keep desktop commands and general questions on their usual routes."""
    return (len(text) <= 800 and len(_currency(text)) <= 1 and len(re.findall(r"\b\d+\b", text)) >= 2
            and re.search(r"\bhow (?:many|much)\b", text, re.I)
            and re.search(r"\b(?:add|remove|split|divide|share|left|remain|each|per|altogether|total)\b", text, re.I)
            and not re.search(r"\b(?:open|search|find|send|click|write|save|file|today|current|screen|explain)\b", text, re.I))


def solve(text, llm, cancel):
    """Ask for the calculation, then do the arithmetic independently."""
    messages = [
        {"role": "system", "content": (
            "Translate this arithmetic story into one expression. Use only numbers, + - * / "
            "and parentheses. Convert number words to digits. Group all changes before "
            "dividing into equal shares. Return the expression only, without an equals sign "
            "or final answer. If the facts are insufficient return UNKNOWN.")},
        {"role": "user", "content": text},
    ]
    chunks = []
    llm.chat_stream(messages, chunks.append, cancel)
    expression = "".join(chunks).strip()
    if cancel.is_set() or not re.search(r"[\d)]\s*[+*/-]", expression):
        return None
    # Reject plans that invent or silently discard quantities.
    words = "zero one two three four five six seven eight nine ten eleven twelve".split()
    given = re.findall(r"\d+(?:\.\d+)?", text)
    given.extend(str(words.index(w)) for w in re.findall(r"[a-z]+", text.lower()) if w in words)
    if sorted(given) != sorted(re.findall(r"\d+(?:\.\d+)?", expression)):
        return None
    result = evaluate(expression)
    if result is None:
        return None
    if reply_kind(text) == "amount":
        return _amount(result, text)
    return result if _FORMAT.search(text) else f"{expression} = {result}"