# === Extra cell for 05_finetune (Colab): LoRA model -> predictions for test.csv ===
# Paste at the end of the notebook and run. It needs test.csv and sample_submission.csv
# (a file-upload box will appear). Progress is saved every batch, so if Colab
# disconnects, run this cell again and it continues from where it stopped.
import os, gc, time, torch, pandas as pd
from unsloth import FastModel
from unsloth.chat_templates import get_chat_template

from google.colab import files
if not (find("test.csv") and find("sample_submission.csv")):
    print("Upload: test.csv, sample_submission.csv"); files.upload()
test = pd.read_csv(find("test.csv")); sample = pd.read_csv(find("sample_submission.csv"))

# free the base model from the previous cell
for name in ["base_model", "model", "trainer"]:
    if name in globals(): del globals()[name]
gc.collect(); torch.cuda.empty_cache()

# base MamayLM in 4-bit + our LoRA adapter, exactly as in the validation run
ft_model, ft_tok = FastModel.from_pretrained(model_name=f"{WORK}/adapter", max_seq_length=MAX_LEN,
                                             load_in_4bit=True, token=HF_WRITE)
ft_tok = get_chat_template(ft_tok, chat_template="gemma-3"); FastModel.for_inference(ft_model)

PART = f"{OUT}/lora_cot_test_partial.csv"
done = pd.read_csv(PART) if os.path.exists(PART) else pd.DataFrame(columns=["id", "raw"])
todo = test[~test.id.isin(set(done.id))]
print(f"done {len(done)}, to do {len(todo)}")

B = 32                                   # bigger batch than validation (16) = faster; lower to 16 if out of memory
t = getattr(ft_tok, "tokenizer", ft_tok); t.padding_side = "left"
t0 = time.time()
for i in range(0, len(todo), B):
    chunk = todo.iloc[i:i + B]
    texts = [ft_tok.apply_chat_template(build_messages(s, "cot"), tokenize=False, add_generation_prompt=True)
             for s in chunk.statement]
    enc = t(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
    with torch.no_grad():
        g = ft_model.generate(**enc, max_new_tokens=EVAL_MAX_NEW, do_sample=False, pad_token_id=t.pad_token_id)
    outs = t.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    done = pd.concat([done, pd.DataFrame({"id": chunk.id.values, "raw": outs})], ignore_index=True)
    done.to_csv(PART, index=False)
    n = len(done); rate = (time.time() - t0) / max(1, n - (len(test) - len(todo)))
    print(f"  {n}/{len(test)}  ~{rate * (len(test) - n) / 60:.0f} min left", flush=True)

res = test[["id", "statement"]].merge(done, on="id", how="left")
res["pred"] = [to_canonical(extract_answer(str(o)), s) for o, s in zip(res.raw, res.statement)]
res.to_csv(f"{OUT}/mamay_lora_cot_test_raw.csv", index=False)
sub = save_submission(test, dict(zip(res.id, res.pred)), sample, f"{OUT}/submission_mamay_lora_cot.csv")
print("empty answers:", (sub.answer == "0").sum(), "| rows:", len(sub)); display(sub.head())
files.download(f"{OUT}/submission_mamay_lora_cot.csv")
