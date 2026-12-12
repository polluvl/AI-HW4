"""Our own synthetic grade-5 problems (bonus part).

Every generator returns (statement, exact_answer). The phrasing mirrors the problem *types* we saw in train.csv,
the numbers are new random numbers, and the answer is computed exactly with Fraction by our code.
These problems are ONLY used as training data for fine-tuning (never to answer test problems).
"""
import math
import random
from fractions import Fraction as F

from hw4_utils import to_canonical


def plural(n, one, few, many):
    """Ukrainian noun form for a number: 1 стілець, 2 стільці, 5 стільців."""
    n = abs(n) % 100
    if 11 <= n <= 14:
        return many
    return one if n % 10 == 1 else few if n % 10 in (2, 3, 4) else many


def dec(x: F) -> str:
    """Fraction with finite decimal -> '8,586' (Ukrainian comma)."""
    return to_canonical(x, "0,1").replace(".", ",")


R = random.Random()


def ri(a, b):
    return R.randint(a, b)


# ----------------------------------------------------------------------------- numbers
def n_add():
    a, b = ri(100, 999), ri(100, 999)
    return f"Обчисли: {a} + {b}", F(a + b)


def n_sub():
    a = ri(200, 999); b = ri(100, a - 1)
    return f"Обчисли: {a} - {b}", F(a - b)


def n_mul():
    a = ri(12, 499); b = ri(2, 99)
    return f"Обчисли: {a} × {b}", F(a * b)


def n_div():
    b = ri(2, 9); q = ri(101, 9999)
    return f"Обчисли: {q * b} : {b}", F(q)


def n_divrem():
    b = ri(3, 12); a = ri(b * 3, 200)
    if R.random() < 0.55:
        return f"Знайди неповну частку від ділення {a} на {b}.", F(a // b)
    return f"Знайди остачу від ділення {a} на {b}.", F(a % b)


def n_divtest():
    d = R.choice([2, 3, 5, 9, 10])
    nums = [ri(100, 999) for _ in range(8)]
    return (f"Скільки з чисел {', '.join(map(str, nums))} діляться на {d}?",
            F(sum(x % d == 0 for x in nums)))


def n_gcd():
    g = R.choice([2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 15, 16, 18])
    a, b = ri(2, 12) * g, ri(2, 12) * g
    while a == b:
        b = ri(2, 12) * g
    return f"Знайди найбільший спільний дільник чисел {a} і {b}.", F(math.gcd(a, b))


def n_lcm():
    a, b = ri(4, 64), ri(4, 64)
    while a == b:
        b = ri(4, 64)
    return f"Знайди найменше спільне кратне чисел {a} і {b}.", F(a * b // math.gcd(a, b))


def n_order():
    b, c = ri(2, 20), ri(2, 9)
    if R.random() < 0.5:
        a = ri(10, 150)
        return f"Обчисли: {a} + {b} × {c}", F(a + b * c)
    a = ri(b * c, b * c + 100)
    return f"Обчисли: {a} - {b} × {c}", F(a - b * c)


SUP = {2: "²", 3: "³", 4: "⁴", 5: "⁵"}


def n_power():
    e = R.choice([2, 2, 2, 3, 3, 4, 5])
    base = ri(2, {2: 20, 3: 10, 4: 6, 5: 4}[e])
    p = base ** e
    r = R.random()
    if r < 0.3:
        return f"Обчисли: {base}{SUP[e]}", F(p)
    k = ri(2, 40)
    if r < 0.65:
        return f"Обчисли: {base}{SUP[e]} + {k}", F(p + k)
    k = min(k, p - 1)
    return f"Обчисли: {base}{SUP[e]} - {k}", F(p - k)


def n_round():
    place, word = R.choice([(10, "десятків"), (100, "сотень"), (1000, "тисяч")])
    n = ri(place * 2, 999999 if place == 1000 else 99999)
    r = (n + place // 2) // place * place  # school rounding (half up)
    return f"Округли число {n} до {word}.", F(r)


# ----------------------------------------------------------------------------- decimals
def d_add():
    a, b = F(ri(11, 99), 10), F(ri(11, 99), 10)
    return f"Обчисли: {dec(a)} + {dec(b)}", a + b


def d_sub():
    a = F(ri(500, 2999), 100); b = F(ri(10, int(a * 10) - 1), 10)
    return f"Обчисли: {dec(a)} - {dec(b)}", a - b


def d_mul10():
    k = R.choice([10, 100, 1000])
    a = F(ri(1, 9999), R.choice([10, 100, 1000]))
    if a.denominator == 1:
        a += F(1, 10)
    if R.random() < 0.5:
        return f"Обчисли: {dec(a)} × {k}", a * k
    return f"Обчисли: {dec(a)} : {k}", a / k


# ----------------------------------------------------------------------------- fractions
def f_reduce():
    g = ri(2, 12); a = ri(1, 15); b = ri(a + 1, 20)
    while math.gcd(a, b) != 1:
        b = ri(a + 1, 20)
    num, den = a * g, b * g
    t = R.random()
    if t < 0.4:
        return f"Скороти дріб {num}/{den} повністю. Який чисельник має скорочений дріб?", F(a)
    if t < 0.75:
        return f"Скороти дріб {num}/{den} повністю. Який знаменник має скорочений дріб?", F(b)
    return f"На яке найбільше число можна скоротити дріб {num}/{den}?", F(g)


def f_mixed():
    den = ri(2, 12); whole = ri(1, 12); rem = ri(1, den - 1)
    num = whole * den + rem
    if R.random() < 0.5:
        return f"Виділи цілу частину неправильного дробу {num}/{den}.", F(whole)
    return (f"Запиши неправильний дріб {num}/{den} мішаним числом. Яка в нього дробова частина?",
            F(rem, den))


# ----------------------------------------------------------------------------- equations
def eq_add_sub():
    x, a = ri(5, 500), ri(5, 500)
    t = ri(0, 3)
    if t == 0:
        return f"Розв'яжи рівняння: x + {a} = {x + a}", F(x)
    if t == 1:
        return f"Розв'яжи рівняння: {a} + x = {x + a}", F(x)
    if t == 2:  # x - a = c  ->  x = a + c
        c = x
        return f"Розв'яжи рівняння: x - {a} = {c}", F(a + c)
    big = x + a
    return f"Розв'яжи рівняння: {big} - x = {a}", F(x)


def eq_mul():
    x, a = ri(2, 40), ri(2, 15)
    t = ri(0, 3)
    if t == 0:
        return f"Розв'яжи рівняння: x × {a} = {x * a}", F(x)
    if t == 1:
        return f"Розв'яжи рівняння: {a} × x = {x * a}", F(x)
    if t == 2:
        return f"Розв'яжи рівняння: x : {a} = {x}", F(x * a)
    return f"Розв'яжи рівняння: {x * a} : x = {a}", F(x)


# ----------------------------------------------------------------------------- units
LEN = {"мм": 1, "см": 10, "дм": 100, "м": 1000, "км": 1000000}
LEN_ACC = {"мм": "міліметри", "см": "сантиметри", "дм": "дециметри", "м": "метри", "км": "кілометри"}
LEN_LOC = {"мм": "міліметрах", "см": "сантиметрах", "дм": "дециметрах", "м": "метрах"}
MASS = {"г": 1, "кг": 1000, "ц": 100000, "т": 1000000}
MASS_ACC = {"г": "грами", "кг": "кілограми", "ц": "центнери", "т": "тонни"}
MASS_LOC = {"г": "грамах", "кг": "кілограмах", "ц": "центнерах"}
TIME = {"с": 1, "хв": 60, "год": 3600}
TIME_ACC = {"с": "секунди", "хв": "хвилини", "год": "години"}
TIME_LOC = {"с": "секундах", "хв": "хвилинах"}


def _convert(table, acc, loc, neighbours):
    units = list(table)
    if R.random() < 0.65:  # simple conversion, result is a whole number
        big, small = R.choice(neighbours)
        k = table[big] // table[small]
        n = ri(2, 60)
        if R.random() < 0.5:
            return f"Переведи {n} {big} у {acc[small]}.", F(n * k)
        return f"Переведи {n * k} {small} у {acc[big]}.", F(n)
    big, small = R.choice([p for p in neighbours if p[1] in loc])
    k = table[big] // table[small]
    a, b = ri(2, 20), ri(1, k - 1)
    return f"Запиши в {loc[small]}: {a} {big} {b} {small}.", F(a * k + b)


def u_len():
    return _convert(LEN, LEN_ACC, LEN_LOC, [("см", "мм"), ("дм", "см"), ("м", "дм"), ("м", "см"),
                                            ("м", "мм"), ("км", "м"), ("дм", "мм")])


def u_mass():
    return _convert(MASS, MASS_ACC, MASS_LOC, [("кг", "г"), ("ц", "кг"), ("т", "ц"), ("т", "кг")])


def u_time():
    return _convert(TIME, TIME_ACC, TIME_LOC, [("хв", "с"), ("год", "хв")])


# ----------------------------------------------------------------------------- geometry
def g_area():
    a = ri(2, 30); unit = R.choice(["мм", "см", "дм", "м", "км"])
    obj = R.choice(["квадрата", "квадратного аркуша", "квадратної ділянки"])
    return f"Площа {obj} дорівнює {a * a} {unit}². Знайди довжину сторони.", F(a)


def g_perim():
    a = ri(2, 70); unit = R.choice(["мм", "см", "дм", "м", "км"])
    obj = R.choice(["квадрата", "квадратної ділянки"])
    return f"Периметр {obj} дорівнює {4 * a} {unit}. Знайди довжину сторони.", F(a)


def g_vol():
    unit = R.choice(["см", "дм", "м"]); t = ri(0, 2)
    if t == 0:
        s, h = ri(5, 90), ri(2, 12)
        return (f"Об'єм прямокутного паралелепіпеда дорівнює {s * h} {unit}³, площа його основи {s} {unit}². "
                f"Знайди висоту.", F(h))
    if t == 1:
        a = ri(2, 15)
        return f"Знайди об'єм куба з ребром {a} {unit}.", F(a ** 3)
    a, b, c = ri(2, 12), ri(2, 12), ri(2, 12)
    obj = R.choice(["Ящик", "Акваріум", "Контейнер", "Басейн"])
    return (f"{obj} має форму прямокутного паралелепіпеда з довжиною {a} {unit}, шириною {b} {unit} "
            f"і висотою {c} {unit}. Знайди його об'єм.", F(a * b * c))


# ----------------------------------------------------------------------------- word problems
MOVERS = [("Потяг рухається", 60, 120), ("Катер пливе", 20, 40), ("Велосипедист їде", 10, 20),
          ("Туристична група йде", 3, 6), ("Автобус їде", 40, 80), ("Літак летить", 600, 900)]
PAIRS = [("два автобуси", "виїхали", 40, 90), ("два велосипедисти", "виїхали", 10, 25),
         ("два потяги", "вирушили", 60, 120), ("два катери", "вирушили", 20, 40)]


def motion():
    t = ri(0, 3)
    if t < 3:
        who, lo, hi = R.choice(MOVERS); v, h = ri(lo, hi), ri(2, 9)
        if t == 0:
            return (f"{who} зі сталою швидкістю {v} км/год. Яку відстань подолано за {h} год? "
                    f"Відповідь дай у км.", F(v * h))
        if t == 1:
            return f"{who} рівномірно й долає {v * h} км за {h} год. Знайди швидкість руху в км/год.", F(v)
        return f"{who} зі сталою швидкістю {v} км/год. Весь шлях становить {v * h} км. Скільки годин триває рух?", F(h)
    who, verb, lo, hi = R.choice(PAIRS); v1, v2, h = ri(lo, hi), ri(lo, hi), ri(2, 9)
    return (f"Назустріч одне одному одночасно {verb} {who}. Швидкість першого {v1} км/год, швидкість другого "
            f"{v2} км/год. Вони зустрілися через {h} год. Яка була початкова відстань між ними, у км?",
            F((v1 + v2) * h))


def p_pct():
    p = R.choice([5, 10, 20, 25, 40, 50, 60, 75, 80])
    unit = F(100, math.gcd(100, p))          # whole numbers only
    t = ri(0, 5)
    if t == 0:
        n = int(unit) * ri(2, 40)
        return f"Знайди {p}% від числа {n}.", F(n * p, 100)
    if t == 1:
        whole = int(unit) * ri(2, 40)
        return f"Знайди число, якщо його {p}% становлять {whole * p // 100}.", F(whole)
    if t == 2:
        price = int(unit) * ri(2, 40)
        return (f"Ціна товару {price} грн. Знижка становить {p}% від ціни. Скільки гривень становить знижка?",
                F(price * p, 100))
    if t == 3:
        price = int(unit) * ri(2, 40)
        return (f"Знижка становить {p}% від ціни, і це {price * p // 100} грн. "
                f"Скільки гривень коштував товар без знижки?", F(price))
    if t == 4:
        route = int(unit) * ri(1, 20)
        return (f"Туристи пройшли {p}% маршруту, і це {route * p // 100} км. "
                f"Яка довжина всього маршруту в кілометрах?", F(route))
    route = int(unit) * ri(1, 20)
    return (f"Довжина маршруту {route} км. Туристи вже пройшли {p}% маршруту. "
            f"Скільки кілометрів вони пройшли?", F(route * p, 100))


def avg():
    k = ri(3, 5); mean = ri(10, 45)
    xs = [mean + ri(-9, 9) for _ in range(k - 1)]
    xs.append(mean * k - sum(xs))
    if min(xs) < 1:
        return avg()
    t = ri(0, 3); s = ", ".join
    if t == 0:
        nums = s(map(str, xs[:-1])) + f" і {xs[-1]}"
        return f"Знайди середнє арифметичне чисел {nums}.", F(mean)
    if t == 1:
        return (f"Протягом кількох днів вимірювали довжину тіні дерева: {s(f'{x} см' for x in xs)}. "
                f"Знайди середню довжину тіні в сантиметрах.", F(mean))
    if t == 2:
        return (f"Температура повітря протягом кількох днів: {s(f'{x} °C' for x in xs)}. "
                f"Знайди середню температуру в градусах Цельсія.", F(mean))
    return (f"У кількох відрах було води: {s(f'{x} л' for x in xs)}. "
            f"Скільки літрів води в середньому було в одному відрі?", F(mean))


def word1():
    t = ri(0, 6)
    if t == 0:
        a, b = ri(5, 60), ri(2, 12)
        return (f"У кожному кошику є {a} {plural(a, 'груша', 'груші', 'груш')}. Усього є {b} "
                f"{plural(b, 'кошик', 'кошики', 'кошиків')}. Скільки груш у всіх кошиках разом?", F(a * b))
    if t == 1:
        p, n = ri(5, 60), ri(2, 15)
        return (f"Один зошит коштує {p} грн. Скільки гривень треба заплатити за {n} "
                f"{plural(n, 'зошит', 'зошити', 'зошитів')}?", F(p * n))
    if t == 2:
        p, n = ri(5, 60), ri(2, 12)
        return (f"Заплатили {p * n} грн за {n} {plural(n, 'зошит', 'зошити', 'зошитів')}, усі зошити однакові. "
                f"Скільки гривень коштує один зошит?", F(p))
    if t == 3:
        a = ri(200, 900); b = ri(100, a - 1)
        return f"Довжина першої стежки {a} м, а довжина другої стежки {b} м. На скільки метрів перша стежка довша?", F(a - b)
    if t == 4:
        a, b = ri(100, 800), ri(50, 400)
        return (f"На складі було {a} {plural(a, 'стілець', 'стільці', 'стільців')}, а потім привезли ще {b} "
                f"{plural(b, 'стілець', 'стільці', 'стільців')}. Скільки стільців стало на складі?", F(a + b))
    if t == 5:
        k, d = ri(3, 12), ri(2, 9)
        return f"Туристична група щодня проходить {k} км. Скільки кілометрів вона пройде за {d} днів?", F(k * d)
    rows, per = ri(4, 12), ri(10, 40)
    return (f"У залі порівну розставили {rows * per} {plural(rows * per, 'стілець', 'стільці', 'стільців')} у {rows} "
            f"{plural(rows, 'ряд', 'ряди', 'рядів')}. Скільки стільців у кожному ряду?", F(per))


def word2():
    t = ri(0, 5)
    if t == 0:
        L = ri(300, 900); a = ri(50, L // 2); b = ri(20, L - a - 10)
        return (f"Довжина стрічки {L} см. Спершу відрізали {a} см, а потім ще {b} см. "
                f"Скільки сантиметрів стрічки лишилося?", F(L - a - b))
    if t == 1:
        V = ri(300, 900); a = ri(50, V // 2); b = ri(20, V - a - 10)
        return (f"У баку було {V} л води. Уранці використали {a} л, а ввечері ще {b} л. "
                f"Скільки літрів води лишилося?", F(V - a - b))
    if t == 2:
        k = ri(3, 9); per = ri(10, 40); a = ri(20, per * k - 5); b = per * k - a
        return (f"Першого дня зібрали {a} кг яблук, другого дня зібрали {b} кг. Усі яблука порівну розклали у {k} "
                f"ящиків. Скільки кілограмів яблук у кожному ящику?", F(per))
    if t == 3:
        n, per, extra = ri(3, 12), ri(3, 25), ri(2, 30)
        return (f"Купили {n} {plural(n, 'пакет', 'пакети', 'пакетів')}. У кожному пакеті є {per} "
                f"{plural(per, 'яблуко', 'яблука', 'яблук')}, а ще окремо є {extra} "
                f"{plural(extra, 'яблуко', 'яблука', 'яблук')}. Скільки всього яблук?", F(n * per + extra))
    if t == 4:
        a, b = ri(2, 15), ri(2, 15); pa, pb = ri(10, 40), ri(20, 80)
        return (f"Продали {a} {plural(a, 'квиток', 'квитки', 'квитків')} для дітей по {pa} грн і {b} "
                f"{plural(b, 'квиток', 'квитки', 'квитків')} для дорослих по {pb} грн. Скільки гривень виручили?",
                F(a * pa + b * pb))
    a = ri(100, 500); b = ri(50, 300); c = ri(50, a + b - 10)
    return (f"У шкільному магазині було {a} {plural(a, 'зошит', 'зошити', 'зошитів')}. Привезли ще {b} "
            f"{plural(b, 'зошит', 'зошити', 'зошитів')}, а потім продали {c} {plural(c, 'зошит', 'зошити', 'зошитів')}. "
            f"Скільки зошитів стало в магазині?", F(a + b - c))


GENERATORS = {
    "AVG": avg, "D-ADD": d_add, "D-MUL10": d_mul10, "D-SUB": d_sub, "EQ-ADD-SUB": eq_add_sub, "EQ-MUL": eq_mul,
    "F-MIXED": f_mixed, "F-REDUCE": f_reduce, "G-AREA": g_area, "G-PERIM": g_perim, "G-VOL": g_vol,
    "MOTION": motion, "N-ADD-MULTI": n_add, "N-DIV-MULTI": n_div, "N-DIVREM": n_divrem, "N-DIVTEST": n_divtest,
    "N-GCD": n_gcd, "N-LCM": n_lcm, "N-MUL-MULTI": n_mul, "N-ORDER": n_order, "N-POWER": n_power,
    "N-ROUND": n_round, "N-SUB-MULTI": n_sub, "P-PCT": p_pct, "U-LEN": u_len, "U-MASS": u_mass,
    "U-TIME": u_time, "WORD-1": word1, "WORD-2": word2,
}


def generate(n_per_skill=60, seed=2026, exclude=()):
    """List of dicts (skill, statement, answer[canonical]). `exclude` = statements never to produce
    (we pass train+test statements so no synthetic problem coincides with a real one)."""
    R.seed(seed)
    exclude, rows, seen = set(exclude), [], set()
    for skill, gen in GENERATORS.items():
        k, tries = 0, 0
        while k < n_per_skill and tries < n_per_skill * 50:
            tries += 1
            st, ans = gen()
            if st in exclude or st in seen:
                continue
            seen.add(st)
            rows.append({"id": f"syn{len(rows):05d}", "skill": skill, "statement": st,
                         "answer": to_canonical(ans, st)})
            k += 1
    return rows
