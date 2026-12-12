"""Final submission: majority vote of 3 answers per problem.

  1. MamayLM + our LoRA, zero-shot CoT   (results/lora/submission_mamay_lora_cot.csv)
  2. MamayLM base, few-shot CoT          (results/mamay/mamay_fewshot_cot_test_pred.csv)
  3. MamayLM base, few-shot PoT          (results/mamay/mamay_fewshot_pot_test_pred.csv)

The answer given by at least 2 of 3 wins; if all 3 differ, the LoRA answer is used.
Also prints the same vote on the validation split (306 rows) as a check.
Run from the code/ folder:  python scripts/make_final_vote.py
"""
from collections import Counter
import pandas as pd

ORDER = ["lora", "fewshot_cot", "fewshot_pot"]          # tie -> the first one


def vote(answers):
    answers = [a for a in answers if isinstance(a, str) and a != ""]
    counts = Counter(answers)
    best = max(counts.values())
    return next(a for a in answers if counts[a] == best)


def load(path, col):
    return pd.read_csv(path, dtype=str).set_index("id")[col]


# --- validation check -------------------------------------------------------
val = {"lora": load("results/ft/mamay_lora_cot_val.csv", "pred"),
       "fewshot_cot": load("results/mamay/mamay_fewshot_cot_val.csv", "pred"),
       "fewshot_pot": load("results/mamay/mamay_fewshot_pot_val.csv", "pred")}
gold = load("results/ft/mamay_lora_cot_val.csv", "answer")
pred = {i: vote([val[k].get(i) for k in ORDER]) for i in gold.index}
print(f"val accuracy of the vote: {(pd.Series(pred) == gold).mean():.4f}  (306 rows)")

# --- test submission --------------------------------------------------------
test = {"lora": load("results/lora/submission_mamay_lora_cot.csv", "answer"),
        "fewshot_cot": load("results/mamay/mamay_fewshot_cot_test_pred.csv", "pred"),
        "fewshot_pot": load("results/mamay/mamay_fewshot_pot_test_pred.csv", "pred")}
ids = test["lora"].index                                  # already in sample-submission order
sub = pd.DataFrame({"id": ids, "answer": [vote([test[k].get(i) for k in ORDER]) for i in ids]})
assert len(sub) == 3561 and sub.id.is_unique
sub.to_csv("results/lora/submission_vote_lora_fscot_fspot.csv", index=False)
print("saved results/lora/submission_vote_lora_fscot_fspot.csv,",
      f"{(sub.answer.values == test['lora'].values).mean():.3f} of answers equal to LoRA alone")
