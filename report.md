---
title: HW4 -- Ukrainian School Math with Small LLMs
author: Polina Lukashenko
course: Artificial Intelligence · UCU
date: 2026-12-13
---

<!--
КАРКАС ЗВІТУ. Текст пишеш ти (правило курсу: AI допомагає з кодом, не з текстом звіту).
- Ліміт: 1–2 сторінки ТЕКСТУ; таблиці й рисунки можна винести в Appendix.
- Під кожним заголовком у коментарі — що туди написати і які цифри використати.
- Ці коментарі на сайті не видно, але краще видалити їх перед здачею.
- Мова — на твій вибір (українська або англійська), головне — одна на весь звіт.
-->

## 1. Task and setup

<!-- 3–4 речення:
- задача: 3561 шкільна задача (5 клас), відповідь — одне число; метрика exact match;
  public 30 % / private 70 %; відповідати можуть лише Gemma-3-4B-it або MamayLM-4B.
- дані: train 1526, 29 skills з однаковими пропорціями в train і test.
- валідація: один фіксований split 80/20, стратифікований за skill, seed 42 → fit 1220 / val 306;
  усі підходи порівнювались на ньому (шум ≈ ±1.7 п.п.).
- формат відповіді: правило з EDA (дріб чи десяткове — залежить від умови, 160/160 у train).
- залізо: Kaggle 2×T4 (fp32, бо нема bf16, а fp16 переповнюється), Colab T4 для fine-tuning. -->

## 2. Prompting and inference

<!-- 1 абзац + таблиця 1 (Appendix):
- які стратегії порівнювали (direct, CoT, plan, PoT = tool use, cot_code, few-shot CoT/PoT) на обох моделях;
- головні числа: direct 73.9 → CoT 86.9 → few-shot CoT 91.8 (MamayLM);
  MamayLM краща за Gemma на текстових стратегіях (+3–4 п.п.), на кодових — ні;
- few-shot приклади: власні перевірені розв'язки моделі на fit-задачах того ж skill (не з val).
- голосування 3 стратегій: 93.8 val / 0.929 public; чому працює (помилки різні: CoT — арифметика,
  PoT — постановка задачі; обидві праві на 82 %, хоча б одна — на 95 %). -->

## 3. Error analysis

<!-- 1 абзац + рисунок per-skill (Appendix):
- 25 помилок few-shot CoT з 306: ~третина — «майже влучили» (арифметичні описки), лише 2 збігаються з typical_errors;
- приклади: 244 × 42 → 10080 (CoT), x − 80 = 266 → 186 (PoT записав віднімання);
- виправлення парсера (брали перше число в рядку відповіді → беремо останнє);
- слабкі skills до fine-tuning: N-GCD, N-ROUND, D-ADD, N-SUB-MULTI. -->

## 4. Fine-tuning

<!-- 1–2 абзаци + таблиця 2 + рисунок loss:
- дані: вчитель Qwen3-4B (open, no-thinking) писав розв'язки для 1220 fit + 1740 синтетичних задач
  (наші генератори, 60 × 29 skills, відповідь рахує код);
- перевірка: rejection sampling — лишаємо лише розв'язки з точною правильною відповіддю й українською мовою
  (greedy, далі до 4 спроб T=0.7) → 2727 прикладів;
- метод: QLoRA (Unsloth, база 4-bit) на MamayLM, r=16, alpha=16, attention+MLP, loss лише на відповіді,
  2 епохи, lr 2e-4, batch 16, 342 кроки, ~30 хв на T4, loss 0.47 → 0.07;
- результат: base 81.0 → LoRA 96.7 на val (той самий 4-bit і промпт); на тесті LoRA сама 0.956 > 0.929;
- що виграло (N-GCD 0.20→0.90, N-ROUND 0.33→1.00, D-ADD 0.45→1.00), що програло (F-MIXED 1.00→0.71);
- обмеження: мовний фільтр викидав розв'язки з x, S, V → рівнянь і геометрії в даних менше;
  4-bit сам знижує базу (86.9 fp32 → 81.0). -->

## 5. Final submission and conclusions

<!-- 1 абзац:
- фінал: голосування LoRA CoT + few-shot CoT + few-shot PoT → 98.4 val, 0.975 public
  (обрані фінальними: 0.975 і 0.956);
- найбільший приріст: fine-tuning (+15.7 п.п. до тієї ж моделі, +2.9 до найкращого промпту);
  серед промптів — CoT (+13 п.п.);
- що не спрацювало: plan-then-solve, zero-shot PoT, vLLM на T4;
- чесно: склад фінального голосування обрано на val (можливий легкий оптимізм; але val 0.984 ≈ public 0.975);
- що далі: DPO на парах правильний/неправильний розв'язок, ablation «з синтетикою / без». -->

## Appendix

**Table 1.** Validation accuracy (306 problems, greedy decoding, fp32).

| Strategy | Gemma-3-4B | MamayLM-4B |
|---|---|---|
| direct | 0.696 | 0.739 |
| cot | 0.833 | 0.869 |
| plan | – | 0.824 |
| pot (tool use) | 0.797 | 0.775 |
| cot_code | – | 0.797 |
| few-shot cot | 0.892 | 0.918 |
| few-shot pot | 0.859 | 0.853 |
| vote of 3 strategies | 0.925 | 0.938 |

**Table 2.** Fine-tuning and final submissions (MamayLM).

| Model | Val (306) | Public LB |
|---|---|---|
| base, zero-shot CoT, fp32 | 0.869 | 0.849 |
| base, zero-shot CoT, 4-bit | 0.810 | – |
| vote: few-shot CoT + few-shot PoT + cot_code | 0.938 | 0.929 |
| + LoRA, zero-shot CoT, 4-bit | 0.967 | 0.956 |
| vote: LoRA CoT + few-shot CoT + few-shot PoT | **0.984** | **0.975** |

![Strategies on both models](images/strategies_both_models.png)

![Per-skill accuracy, MamayLM](images/per_skill_mamay.png)

![LoRA training loss](images/ft_train_loss.png)

Code and instructions: `code/README.md`. Adapter and model card:
<https://huggingface.co/polluvl/MamayLM-4B-ua-school-math-lora>
