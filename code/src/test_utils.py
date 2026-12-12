import sys; sys.path.insert(0, "src")
import pandas as pd
from fractions import Fraction as F
from hw4_utils import *
tr = pd.read_csv("data/train.csv")
# 1) canonical round-trip on ALL train answers
bad = [(r.answer, to_canonical(parse_number(str(r.answer)), r.statement)) for r in tr.itertuples()
       if to_canonical(parse_number(str(r.answer)), r.statement) != str(r.answer)]
print("round-trip mismatches:", len(bad), bad[:5])
# 2) format rule from exact value
assert to_canonical(F(926, 1000), "Обчисли: 926 : 1000") == "463/500"
assert to_canonical(F(1012, 1000000), "Обчисли: 1,012 : 1000") == "0.001012"
assert to_canonical(0.1 + 0.2, "0,1 + 0,2") == "0.3"
assert to_canonical(3.50, "1,5 + 2") == "3.5"
assert to_canonical(F(6, 3), "") == "2"
# 3) extraction
cases = {"... отже\nВідповідь: 1 220": F(1220), "Відповідь: **17,7** км": F(177, 10),
         "Відповідь: 9/10": F(9, 10), "Відповідь: 3 1/2": F(7, 2), "спочатку 5, потім 12": F(12),
         "Відповідь: 7 5/6, дробова частина – 5/6.": F(5, 6),
         "**Відповідь:** 102 км": F(102), "Відповідь: x = 346\nбо так": F(346), "": None}
for t, exp in cases.items():
    assert extract_answer(t) == exp, (t, extract_answer(t))
# 4) code tool
assert run_code("a = Fraction('8.586')\nanswer = a * 1000") == F(8586)
assert run_code("print(204*87)") == F(17748)
assert run_code("answer = 926/1000") == F(463, 500)
assert run_code("while True: pass", timeout=1) is None
assert run_code("import os\nanswer = 1/0") is None
out = "Ось код:\n```python\nx = 54\nanswer = x % 5\n```\nВідповідь: 4"
assert answer_from_output(out, "pot") == F(4)
assert base_strategy("fewshot_pot") == "pot" and base_strategy("sc_cot_code") == "cot_code"
assert answer_from_output("план...\n```python\nanswer = 266 + 80\n```", "cot_code") == F(346)
assert majority_vote([F(1), F(2), F(2), None]) == F(2)
# 5) split
fit, val = make_split(tr)
print("fit/val:", len(fit), len(val), "| first val ids:", val.id.head(5).tolist())
print("val per skill min/max:", val.skill.value_counts().min(), val.skill.value_counts().max())
msgs = build_messages("Обчисли: 2 + 2", "pot"); print(msgs[0]["content"][:120])
print("ALL TESTS PASSED")
