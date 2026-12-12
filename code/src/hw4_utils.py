"""Shared helpers for HW4: split, prompts, answer extraction, canonical format, safe code execution.

Everything here is plain Python (no GPU), so it is unit-tested locally and copied into the Kaggle notebooks.
"""
import json
import re
import subprocess
import sys
from collections import Counter
from fractions import Fraction

import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
VAL_FRAC = 0.2


# ----------------------------------------------------------------------------- split
def make_split(train: pd.DataFrame, seed: int = SEED, val_frac: float = VAL_FRAC):
    """ONE fixed validation split, stratified by skill. Returns (fit_df, val_df)."""
    fit_idx, val_idx = train_test_split(
        train.index, test_size=val_frac, random_state=seed, stratify=train["skill"]
    )
    return train.loc[fit_idx].reset_index(drop=True), train.loc[val_idx].reset_index(drop=True)


# ----------------------------------------------------------------------------- numbers
_SPACES = re.compile(r"[\s   ]")
# number like: 1 220 | 17,7 | 0.5 | 9/10 | 3 1/2 (mixed)
NUM_RE = re.compile(r"-?\d+[  ]\d+\s*/\s*\d+"           # mixed number 3 1/2
                    r"|-?\d+(?:[    ]\d{3})*(?:[.,]\d+)?(?:\s*/\s*\d+)?")


def parse_number(s: str):
    """Text -> Fraction (exact). Returns None if it is not a number."""
    if s is None:
        return None
    s = str(s).strip().replace("−", "-").replace("−", "-")
    s = s.rstrip(".")
    # mixed number "3 1/2"
    m = re.fullmatch(r"(-?\d+)\s+(\d+)\s*/\s*(\d+)", s)
    if m:
        whole, num, den = int(m[1]), int(m[2]), int(m[3])
        if den == 0:
            return None
        sign = -1 if whole < 0 else 1
        return Fraction(whole) + sign * Fraction(num, den)
    s = _SPACES.sub("", s).replace(",", ".")
    try:
        if "/" in s:
            a, b = s.split("/")
            return Fraction(Fraction(a), Fraction(b))
        return Fraction(s)
    except (ValueError, ZeroDivisionError):
        return None


def statement_has_decimal(statement: str) -> bool:
    """True if the problem text contains a decimal like 8,586.
    Found in EDA: non-integer answers are decimals iff the statement has a decimal (160/160 in train),
    otherwise they are reduced fractions (e.g. 926 : 1000 -> 463/500)."""
    return bool(re.search(r"\d,\d", statement))


def to_canonical(value, statement: str = "") -> str:
    """Fraction/int/float -> canonical string: 1220 | 17.7 | 9/10.
    This only FORMATS the number the model produced; it does not compute anything."""
    if value is None:
        return "0"
    if not isinstance(value, Fraction):
        try:
            value = Fraction(str(value)) if isinstance(value, float) else Fraction(value)
        except (ValueError, TypeError):
            return "0"
    if isinstance(value, Fraction) and value.denominator != 1:
        # float noise like 0.30000000000000004 -> 3/10
        value = value.limit_denominator(10**9)
    if value.denominator == 1:
        return str(value.numerator)
    if statement_has_decimal(statement):
        # exact decimal if the denominator is 2^a*5^b, else rounded to 10 digits
        d = value.denominator
        while d % 2 == 0:
            d //= 2
        while d % 5 == 0:
            d //= 5
        if d == 1:
            from decimal import Decimal, getcontext
            getcontext().prec = 50
            txt = format(Decimal(value.numerator) / Decimal(value.denominator), "f")
        else:
            txt = f"{float(value):.10f}"
        txt = txt.rstrip("0").rstrip(".")
        return txt
    return f"{value.numerator}/{value.denominator}"


# ----------------------------------------------------------------------------- extraction
ANS_MARK = re.compile(r"Відповідь\s*[:：]", re.IGNORECASE)


def extract_answer(text: str):
    """Number after the LAST 'Відповідь:'; if there is none, the last number in the text. -> Fraction or None"""
    if not text:
        return None
    text = text.replace("**", "").replace("$", "").replace("\\boxed", "")
    marks = list(ANS_MARK.finditer(text))
    if marks:
        tail = text[marks[-1].end():]
        line = tail.strip().split("\n")[0]
        nums = NUM_RE.findall(line) or NUM_RE.findall(tail)[:1]
        # last number on the answer line: "Відповідь: 7 5/6, дробова частина – 5/6" -> 5/6
    else:
        nums = NUM_RE.findall(text)
    if not nums:
        return None
    return parse_number(nums[-1])


# ----------------------------------------------------------------------------- code tool
CODE_BLOCK = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL)

_RUNNER = r"""
import sys, math
from fractions import Fraction
src = sys.stdin.read()
ns = {"Fraction": Fraction, "math": math}
import io, contextlib
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    exec(src, ns)
if "answer" in ns:
    v = ns["answer"]
    if isinstance(v, Fraction):
        print("__ANS__", f"{v.numerator}/{v.denominator}")
    else:
        print("__ANS__", repr(v))
else:
    lines = [l for l in buf.getvalue().strip().splitlines() if l.strip()]
    print("__ANS__", lines[-1] if lines else "")
"""


def extract_code(text: str):
    blocks = CODE_BLOCK.findall(text or "")
    if blocks:
        return blocks[-1]
    # unterminated block (generation cut)
    m = re.search(r"```(?:python|py)?\s*\n(.*)", text or "", re.DOTALL)
    return m.group(1) if m else None


def run_code(code: str, timeout: float = 5.0):
    """Execute model-written code in a separate python process with a timeout. -> Fraction or None"""
    if not code:
        return None
    try:
        p = subprocess.run([sys.executable, "-I", "-c", _RUNNER], input=code, capture_output=True,
                           text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None
    for line in reversed(p.stdout.splitlines()):
        if line.startswith("__ANS__"):
            raw = line[len("__ANS__"):].strip().strip("'\"")
            if raw in ("True", "False", "None", ""):
                return None
            try:
                return Fraction(raw) if "/" in raw else Fraction(str(float(raw))) if ("e" in raw.lower()) else parse_number(raw)
            except (ValueError, ZeroDivisionError):
                return None
    return None


# ----------------------------------------------------------------------------- prompts
SYSTEM_HINT = "Ти уважний учитель математики для 5 класу."

PROMPTS = {
    # 1) zero-shot, answer only
    "direct": (
        "Розв'яжи задачу. Не пиши пояснень, напиши лише один рядок у форматі\n"
        "Відповідь: <число>\n\nЗадача: {statement}"
    ),
    # 2) zero-shot chain-of-thought (same style as the organisers' reference)
    "cot": (
        "Розв'яжи задачу крок за кроком. Обчислюй уважно, записуй проміжні результати. "
        "Дроби записуй у вигляді a/b, десяткові дроби — через кому. "
        "В останньому рядку напиши лише: Відповідь: <число> (без одиниць вимірювання і без пояснень)\n\nЗадача: {statement}"
    ),
    # 3) plan-then-solve
    "plan": (
        "Спочатку коротко склади план розв'язання (які дії і в якому порядку), "
        "потім виконай план крок за кроком і перевір результат. "
        "В останньому рядку напиши лише: Відповідь: <число> (без одиниць вимірювання)\n\nЗадача: {statement}"
    ),
    # 4) tool use / program-of-thought: model writes python, WE execute it
    "pot": (
        "Розв'яжи задачу, написавши коротку програму мовою Python. "
        "Запиши кожну величину з умови в окрему змінну, потім обчисли результат і збережи його у змінну answer. "
        "Для дробів використовуй Fraction (вже імпортовано), десяткові числа записуй як Fraction('8.586'). "
        "Не використовуй input() і не друкуй нічого зайвого. Дай код в одному блоці ```python ... ```.\n\n"
        "Задача: {statement}"
    ),
    # 5) hybrid: reason in words (what to compute), let python do the arithmetic
    "cot_code": (
        "Розв'яжи задачу у два етапи.\n"
        "1) Коротко поясни словами, що треба обчислити: які дії і в якому порядку, як перевести одиниці, "
        "як знайти невідоме в рівнянні, що таке відсоток тощо. Самі обчислення не виконуй.\n"
        "2) Напиши програму мовою Python за цим планом в одному блоці ```python ... ```. "
        "Результат збережи у змінну answer. Для дробів використовуй Fraction (вже імпортовано), "
        "десяткові числа записуй як Fraction('8.586').\n\n"
        "Задача: {statement}"
    ),
}

CODE_STRATEGIES = ("pot", "cot_code")


def base_strategy(strategy: str) -> str:
    """'fewshot_pot' -> 'pot', 'sc_cot' -> 'cot', 'cot_code' -> 'cot_code'."""
    for prefix in ("fewshot_", "sc_"):
        if strategy.startswith(prefix):
            strategy = strategy[len(prefix):]
    assert strategy in PROMPTS, strategy
    return strategy


def build_messages(statement: str, strategy: str, demos=None):
    """Chat messages for one problem. demos = list of (statement, assistant_text) for few-shot."""
    template = PROMPTS[base_strategy(strategy)]
    msgs = []
    for d_stmt, d_out in (demos or []):
        msgs.append({"role": "user", "content": template.format(statement=d_stmt)})
        msgs.append({"role": "assistant", "content": d_out})
    msgs.append({"role": "user", "content": template.format(statement=statement)})
    # Gemma has no system role: the chat template merges it into the first user turn anyway,
    # so we just prepend it to the first user message.
    msgs[0] = {"role": "user", "content": SYSTEM_HINT + "\n\n" + msgs[0]["content"]}
    return msgs


def answer_from_output(text: str, strategy: str):
    """Model output -> Fraction (or None). PoT runs the code; falls back to text extraction."""
    if base_strategy(strategy) in CODE_STRATEGIES:
        v = run_code(extract_code(text))
        if v is not None:
            return v
    return extract_answer(text)


def majority_vote(values):
    vals = [v for v in values if v is not None]
    if not vals:
        return None
    return Counter(vals).most_common(1)[0][0]


# ----------------------------------------------------------------------------- scoring
def score(df: pd.DataFrame, pred_col: str = "pred"):
    """Accuracy overall + per skill. Gold and pred are compared as canonical strings (= the Kaggle metric)."""
    ok = df[pred_col].astype(str) == df["answer"].astype(str)
    per_skill = ok.groupby(df["skill"]).mean().sort_values()
    return ok.mean(), per_skill, ok


def save_submission(test: pd.DataFrame, preds: dict, sample: pd.DataFrame, path: str):
    """preds: id -> canonical string. Keeps the sample-submission order, fills missing with '0'."""
    sub = sample[["id"]].copy()
    sub["answer"] = sub["id"].map(preds).fillna("0").astype(str)
    assert len(sub) == len(sample) == len(test) and sub["id"].is_unique
    sub.to_csv(path, index=False)
    return sub
