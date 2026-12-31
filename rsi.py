
import json, os, random, subprocess, time, torch
exec(open("train.py").read().split("base = evaluate(); best = base")[0])

base = evaluate()
if subprocess.run("gh release download best -p model.tar --clobber && tar -xf model.tar", shell=True).returncode == 0:
    model.load_state_dict(AutoModelForCausalLM.from_pretrained("best", torch_dtype=torch.float32).state_dict())
FINAL = TEST
v = random.Random(999)
VAL = {k: [] for k in KINDS}
for k in KINDS:
    while len(VAL[k]) < 200:
        p = problem(v, k)
        if p[0] not in held: VAL[k].append(p)
held |= {q for k in KINDS for q, _ in VAL[k]}

def score(data):
    global TEST
    TEST = data
    return evaluate()

def mutate(rc, now, r):
    weak = {k: 101 - now[k] for k in KINDS}
    total = sum(weak.values())
    mix = {k: 0.5 * rc["mix"][k] + 0.5 * weak[k] / total for k in KINDS}
    return {"lr": rc["lr"] * r.choice([0.5, 1.0, 2.0]), "mix": mix, "chat_every": r.choice([4, 5, 8])}

def train_child(rc, seed):
    global problem
    r = random.Random(seed)
    original = problem
    pick = random.Random(seed + 1)
    mathr = random.Random(seed + 2)
    def weighted(rr, kind):
        return original(rr, pick.choices(KINDS, [rc["mix"][k] for k in KINDS])[0])
    problem = weighted
    opt = torch.optim.AdamW(model.parameters(), lr=rc["lr"], weight_decay=0.01)
    model.train()
    for step in range(200):
        b = chat_batch(r) if step % rc["chat_every"] == 0 else math_batch(mathr)
        model(**b).loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); opt.zero_grad()
    problem = original

copy = lambda: {k: t.clone() for k, t in model.state_dict().items()}
best_w, best = copy(), score(VAL)
recipe = {"lr": 5e-5, "mix": {k: 1/3 for k in KINDS}, "chat_every": 5}
history = [{"generation": 0, "val": best, "final": score(FINAL)}]
r, start, stall = random.Random(11), time.time(), 0

def save():
    json.dump(history, open("rsi.json", "w"), indent=1)
    model.save_pretrained("best"); tok.save_pretrained("best")
    subprocess.run("tar -cf model.tar best && (gh release view rsi >/dev/null 2>&1 || gh release create rsi -t 'Self-improving loop' -n 'Best weights and recipe history') && gh release upload rsi model.tar rsi.json --clobber", shell=True, check=True)

save()
for g in range(1, 7):
    start_w, winner = best_w, None
    for c in range(2):
        rc = mutate(recipe, best, r)
        model.load_state_dict(start_w)
        train_child(rc, 100 * g + c)
        s = score(VAL)
        print(g, c, rc, s, flush=True)
        top = winner[0]["mean"] if winner else best["mean"]
        if s["mean"] > top and s["general_loss"] <= base["general_loss"] * 1.10:
            winner = (s, rc, copy())
    if winner:
        gain = round(winner[0]["mean"] - best["mean"], 2)
        best, recipe, best_w = winner
        stall = 0
    else:
        gain, stall = 0, stall + 1
    model.load_state_dict(best_w)
    history.append({"generation": g, "gain": gain, "recipe": recipe, "val": best, "final": score(FINAL)})
    print(history[-1], flush=True)
    save()
    if stall >= 2 or time.time() - start > 4 * 3600: break
