
import os, json, random, math, subprocess, time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
ROUNDS, STEPS, BATCH = int(os.getenv("ROUNDS", 8)), int(os.getenv("STEPS", 400)), 24
torch.manual_seed(0); torch.set_num_threads(os.cpu_count())
tok = AutoTokenizer.from_pretrained(MODEL)
if tok.pad_token is None: tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32)

def problem(r, kind):
    if kind == "add": a, b = r.randint(10, 999), r.randint(10, 999); return f"{a}+{b}", a + b
    if kind == "sub":
        a, b = sorted((r.randint(10, 999), r.randint(10, 999)), reverse=True); return f"{a}-{b}", a - b
    a, b = r.randint(11, 99), r.randint(2, 9); return f"{a}*{b}", a * b
prompt = lambda q: f"Question: {q} = ?\nAnswer: "
KINDS = ["add", "sub", "mul"]

r = random.Random(123)
TEST = {k: [problem(r, k) for _ in range(200)] for k in KINDS}
held = {q for k in KINDS for q, _ in TEST[k]}

chat = []
for row in load_dataset("HuggingFaceTB/smol-smalltalk", "all", split="train", streaming=True):
    chat.append(tok.apply_chat_template(row["messages"], tokenize=False))
    if len(chat) >= 3000: break
GENERAL, chat = chat[:64], chat[64:]

@torch.no_grad()
def general_loss():
    model.eval(); total = 0
    for i in range(0, len(GENERAL), 8):
        x = tok(GENERAL[i:i+8], return_tensors="pt", padding=True, truncation=True, max_length=256, add_special_tokens=False)
        y = x.input_ids.masked_fill(x.attention_mask == 0, -100)
        total += model(**x, labels=y).loss.item()
    return total / 8

@torch.no_grad()
def evaluate():
    model.eval(); tok.padding_side = "left"; out = {}
    for k in KINDS:
        ok = 0
        for i in range(0, 200, 50):
            part = TEST[k][i:i+50]
            x = tok([prompt(q) for q, _ in part], return_tensors="pt", padding=True)
            g = model.generate(**x, max_new_tokens=8, do_sample=False, pad_token_id=tok.pad_token_id)
            for (q, a), s in zip(part, tok.batch_decode(g[:, x.input_ids.shape[1]:], skip_special_tokens=True)):
                ok += s.strip().split("\n")[0].strip(" .") == str(a)
        out[k] = ok / 2
    tok.padding_side = "right"
    out["mean"] = round(sum(out[k] for k in KINDS) / 3, 2)
    out["general_loss"] = round(general_loss(), 4)
    return out

def math_batch(r):
    seqs = []
    while len(seqs) < BATCH:
        q, a = problem(r, r.choice(KINDS))
        if q in held: continue
        p = tok(prompt(q)).input_ids
        t = tok(str(a), add_special_tokens=False).input_ids + [tok.eos_token_id]
        seqs.append((p + t, [-100] * len(p) + t))
    n = max(len(s) for s, _ in seqs)
    ids = torch.tensor([s + [tok.pad_token_id] * (n - len(s)) for s, _ in seqs])
    lab = torch.tensor([l + [-100] * (n - len(l)) for _, l in seqs])
    mask = torch.tensor([[1] * len(s) + [0] * (n - len(s)) for s, _ in seqs])
    return dict(input_ids=ids, attention_mask=mask, labels=lab)

def chat_batch(r):
    x = tok(r.sample(chat, 4), return_tensors="pt", padding=True, truncation=True, max_length=192, add_special_tokens=False)
    return dict(**x, labels=x.input_ids.masked_fill(x.attention_mask == 0, -100))

def publish(history):
    json.dump(history, open("results.json", "w"), indent=1)
    model.save_pretrained("best"); tok.save_pretrained("best")
    subprocess.run("tar -cf model.tar best && (gh release view best >/dev/null 2>&1 || gh release create best -t 'Best weights' -n 'Best model so far') && gh release upload best model.tar results.json --clobber", shell=True, check=True)

base = evaluate(); best = base
history = [{"round": 0, **base, "kept": True}]; print(history[-1], flush=True)
best_state = {k: v.clone() for k, v in model.state_dict().items()}
lr, r, start = 1e-4, random.Random(7), time.time()
for n in range(1, ROUNDS + 1):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    model.train()
    for step in range(STEPS):
        b = chat_batch(r) if step % 5 == 4 else math_batch(r)
        loss = model(**b).loss; loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); opt.zero_grad()
        if step % 50 == 0: print(n, step, round(loss.item(), 3), flush=True)
    now = evaluate()
    keep = now["mean"] > best["mean"] and now["general_loss"] <= base["general_loss"] * 1.10
    history.append({"round": n, **now, "lr": lr, "kept": keep}); print(history[-1], flush=True)
    if keep:
        best = now; best_state = {k: v.clone() for k, v in model.state_dict().items()}
        publish(history)
    else:
        model.load_state_dict(best_state); lr *= 0.5
    json.dump(history, open("results.json", "w"), indent=1)
    if time.time() - start > 4.5 * 3600: break
model.load_state_dict(best_state); publish(history)
