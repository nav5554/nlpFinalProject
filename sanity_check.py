"""
Sanity check for MDLM-OWT on WikiText-2.

1. Loads the frozen MDLM model from ./mdlm-local (patched to run on Mac).
2. Takes windows of WikiText-2 test text, randomly masks 15% of tokens.
3. Fills them several ways on the SAME masks:
     - one-shot: every mask filled from a single forward pass
     - iterative decoding over STEPS passes with different commit policies:
       confidence, edges-first (heuristic), oracle (upper bound), and the learned
       policies lr / mlp if policies/lr.pt / policies/mlp.pt exist (train_policies.py)
     - adaptive decoding (the number of commits per pass is decided by the policy):
         threshold: commit every masked position whose P(correct) >= a cutoff
         budget:    commit the most likely positions while the expected number of
                    mistakes in this pass, sum of (1 - P(correct)), stays under a budget
       swept over several cutoffs / budgets, reporting average passes (= speed)
4. Prints accuracy, BERTScore, repetition, passes and time, then examples.

Run:  python sanity_check.py
"""

import os
import random
import re
import time

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # CPU fallback for any op MPS lacks

import torch
from datasets import load_dataset
from transformers import AutoModelForMaskedLM, AutoTokenizer

from features import StepTracker, compute_features, load_scorer, predict_full, stack_features

MODEL_NAME = "./mdlm-local"   # your locally patched copy (Mac-compatible)
MASK_ID = 50257          # GPT-2 vocab is 50257 tokens; MDLM adds [MASK] as id 50257
WINDOW = 256             # tokens of context per example (model was trained on 1024)
N_EXAMPLES = 100      # 100 for quick runs; use 300 for final numbers
MASK_RATIO = 0.5
MASKING = "span"         # "span" = contiguous masked runs, "random" = independent per-token coin flips
MEAN_SPAN = 5            # average span length in tokens (span masking only)
MARGIN = 16              # first/last MARGIN tokens of each window are never masked (context on both sides)
STEPS = 32              # passes for fixed-budget decoding (learned policies were trained on 32-pass rollouts)
SEED = 0

# adaptive decoding sweep (set ADAPTIVE = False to skip; each setting is one more full decode)
ADAPTIVE = True
ADAPTIVE_POLICIES = ["confidence", "mlp"]     # add "lr" to compare it too
THRESHOLDS = [0.8, 0.7, 0.5]             # commit every position with P(correct) >= cutoff
BUDGETS = [0.25, 0.5, 1.0, 2.0]               # commit while expected mistakes this pass <= budget
MAX_PASSES = 128                              # safety cap: on the last pass everything left is committed

random.seed(SEED)
torch.manual_seed(SEED)

device = ("mps" if torch.backends.mps.is_available()
          else "cuda" if torch.cuda.is_available() else "cpu")
print(f"device: {device}")

# ---------------------------------------------------------------- model
tok = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForMaskedLM.from_pretrained(MODEL_NAME, trust_remote_code=True)
model = model.to(device).eval()
print(f"params: {sum(p.numel() for p in model.parameters()) / 1e6:.0f}M")


CHUNK = 32               # windows per forward pass (keeps memory bounded)


def predict(x):
    """(conf, guess, margin, entropy) per position, in chunks of CHUNK windows; see features.py."""
    return predict_full(model, x, MASK_ID, CHUNK)


# learned commit policies (trained by train_policies.py); skipped if not trained yet
SCORERS = {}
for name in ["lr", "mlp"]:
    path = f"policies/{name}.pt"
    if os.path.exists(path):
        SCORERS[name] = load_scorer(path, device)
print(f"learned policies loaded: {list(SCORERS) or 'none (run train_policies.py)'}")


# ---------------------------------------------------------------- data
def wikitext_detokenize(s):
    """Undo WikiText's word-tokenized formatting so it reads like normal web text."""
    s = s.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")   # 1950 @-@ 51 -> 1950-51
    s = re.sub(r" ('s|'re|'ve|'m|'ll|'d|n't)\b", r"\1", s)                 # Gore 's -> Gore's
    s = re.sub(r" ([,.:;!?])", r"\1", s)                                    # word , -> word,
    s = re.sub(r"\( (.*?) \)", r"(\1)", s)                                 # ( c. 275 ) -> (c. 275)
    s = s.replace("\xa0", " ")                                              # non-breaking spaces
    s = re.sub(r" +", " ", s)                                                # collapse repeated spaces
    return s.strip()


CACHE = "data/wikitext2_test_ids_clean.pt"     # new name so old uncleaned cache is never reused
if os.path.exists(CACHE):
    ids = torch.load(CACHE)                       # fast path: tokenized ids saved on disk
else:
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    raw = [l for l in ds["text"] if l.strip() and not l.strip().startswith("=")]  # drop blanks + headings
    lines = [wikitext_detokenize(l) for l in raw]
    print("cleaning example:\n  before:", raw[0].strip()[:150], "\n  after: ", lines[0][:150])
    ids = tok("\n".join(lines), return_tensors="pt").input_ids[0]
    os.makedirs("data", exist_ok=True)
    torch.save(ids, CACHE)
    print(f"saved {len(ids)} tokens to {CACHE}")

starts = random.sample(range(0, len(ids) - WINDOW), N_EXAMPLES)
targets = torch.stack([ids[s:s + WINDOW] for s in starts]).to(device)   # [N, WINDOW]

def random_mask(n, length):
    """Each token in the maskable middle region is masked independently with prob MASK_RATIO."""
    m = torch.rand(n, length) < MASK_RATIO
    m[:, :MARGIN] = False
    m[:, length - MARGIN:] = False
    return m


def span_mask(n, length):
    """Mask contiguous spans (lengths ~ Poisson(MEAN_SPAN), min 1) inside the middle region
    until exactly MASK_RATIO of the maskable tokens are masked."""
    lo, hi = MARGIN, length - MARGIN            # maskable region is [lo, hi)
    region = hi - lo
    target = int(MASK_RATIO * region)
    m = torch.zeros(n, length, dtype=torch.bool)
    for b in range(n):
        while m[b].sum() < target:
            L = max(1, int(torch.poisson(torch.tensor(float(MEAN_SPAN))).item()))
            L = min(L, region)
            start = random.randint(lo, hi - L)
            m[b, start:start + L] = True
        idx = m[b].nonzero().flatten()           # trim overshoot so every window has exactly `target` masks
        m[b, idx[target:]] = False
    return m


def run_lengths(m):
    """Lengths of consecutive masked runs (for reporting)."""
    out = []
    for row in m.tolist():
        run = 0
        for v in row + [False]:
            if v:
                run += 1
            elif run:
                out.append(run)
                run = 0
    return out


if MASKING == "span":
    mask = span_mask(*targets.shape).to(device)
elif MASKING == "random":
    mask = random_mask(*targets.shape).to(device)
else:
    raise ValueError(f"unknown MASKING: {MASKING}")
runs = run_lengths(mask.cpu())
print(f"masking: {MASKING}  (ratio {MASK_RATIO}, margin {MARGIN})  "
      f"mean masked run = {sum(runs) / len(runs):.1f} tokens, longest = {max(runs)}")
x_masked = targets.clone()
x_masked[mask] = MASK_ID
print(f"masked tokens: {mask.sum().item()} across {N_EXAMPLES} windows of {WINDOW}")

# ---------------------------------------------------------------- one-shot
_, guess, _, _ = predict(x_masked)
one_shot_acc = (guess[mask] == targets[mask]).float().mean().item()
print(f"\n[one-shot: 1 pass]  exact {one_shot_acc:.3f}")

# ---------------------------------------------------------------- iterative decoding
def dist_to_known(still):
    """For each position, distance to the nearest NON-masked token (original text or already committed).
    still: [B, L] bool, True where still masked. Returns [B, L] long. Vectorized over the batch."""
    B, L = still.shape
    pos = torch.arange(L, device=still.device).expand(B, L)
    known = ~still
    big = 10 ** 6
    left = torch.where(known, pos, torch.full_like(pos, -big)).cummax(dim=1).values          # nearest known on the left
    right = torch.where(known, pos, torch.full_like(pos, big)).flip(1).cummin(dim=1).values.flip(1)  # nearest known on the right
    return torch.minimum(pos - left, right - pos)


def commit_probability(policy, conf, guess, still, feats):
    """Each masked position's estimated P(current guess is correct), [B, L].
    confidence: the model's own top-1 probability. lr / mlp: the learned policy (sigmoid of its logit).
    oracle: 1 for correct guesses, ~0 for wrong ones (a tiny confidence term breaks ties)."""
    if policy == "confidence":
        return conf
    if policy == "oracle":
        return (guess == targets).float() + 1e-3 * conf
    if policy in SCORERS:
        p = torch.zeros_like(conf)
        p[still] = torch.sigmoid(SCORERS[policy](stack_features(feats, still)).float())
        return p
    raise ValueError(f"no probability for policy {policy}")


def decode(x_masked, policy, mode="fixed", threshold=None, budget=None):
    """Fill all masks. Returns (filled x [B, L], passes per window [B]).

    policy = "confidence": the model's own confidence (the standard baseline)
    policy = "oracle":     correct guesses first (uses the answer key -> upper bound)
    policy = "edges":      blanks closest to known text first, confidence breaks ties (fixed mode only)
    policy = "lr" / "mlp": the learned policy's P(correct)

    mode = "fixed":     STEPS passes, commit k = ceil(remaining / passes left) top-scoring blanks per pass
    mode = "threshold": commit every blank with P(correct) >= threshold
    mode = "budget":    commit the highest-P blanks while sum of (1 - P) over them stays <= budget
    In the adaptive modes every window commits at least 1 blank per pass (so it never stalls), stops
    as soon as it is full, and commits everything left on pass MAX_PASSES."""
    x = x_masked.clone()
    B, L = x.shape
    tracker = StepTracker()
    n_maskable = L - 2 * MARGIN
    passes = torch.zeros(B, dtype=torch.long, device=x.device)
    rows = torch.arange(B, device=x.device)
    n_passes = STEPS if mode == "fixed" else MAX_PASSES
    for step in range(n_passes):
        still = x == MASK_ID
        active = still.any(1)
        if not active.any():
            break
        passes += active.long()

        # forward pass only on windows that still have masks (finished windows cost nothing)
        conf = torch.zeros(B, L, device=x.device)
        margin = torch.zeros_like(conf)
        ent = torch.zeros_like(conf)
        guess = x.clone()
        c, g, m, e = predict(x[active])
        conf[active], guess[active], margin[active], ent[active] = c, g, m, e
        flipped, dconf, first, stable = tracker.update(guess, conf)
        feats = (compute_features(conf, margin, ent, still, flipped, dconf, first, stable, n_maskable)
                 if policy in SCORERS else None)

        if mode == "fixed":
            if policy == "edges":
                score = -10.0 * dist_to_known(still).float() + conf   # nearest-to-known first
            else:
                score = commit_probability(policy, conf, guess, still, feats)
            score = score.masked_fill(~still, -1e9)
            for b in range(B):
                n_left = still[b].sum().item()
                if n_left == 0:
                    continue
                k = -(-n_left // (STEPS - step))           # ceil: spread remaining evenly over passes
                top = score[b].topk(k).indices
                x[b, top] = guess[b, top]
            continue

        p = commit_probability(policy, conf, guess, still, feats).masked_fill(~still, -1.0)
        if step == MAX_PASSES - 1:
            commit = still.clone()                         # safety cap reached: commit everything left
        elif mode == "threshold":
            commit = still & (p >= threshold)
        elif mode == "budget":
            sp, order = p.sort(dim=1, descending=True)     # masked blanks first, most likely first
            expected_mistakes = (1 - sp.clamp(min=0)).cumsum(1)
            commit = torch.zeros_like(still)
            commit.scatter_(1, order, expected_mistakes <= budget)
            commit &= still
        else:
            raise ValueError(f"unknown mode {mode}")
        best = p.argmax(1)                                 # always commit at least the single best blank
        commit[rows, best] |= still[rows, best]
        x[commit] = guess[commit]
    return x, passes


def run(label, policy, **kw):
    """Decode, time it, and return (filled, exact-match accuracy, average passes, seconds)."""
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    xf, passes = decode(x_masked, policy, **kw)
    if device == "cuda":
        torch.cuda.synchronize()
    secs = time.time() - t0
    acc = (xf[mask] == targets[mask]).float().mean().item()
    avg = passes.float().mean().item()
    print(f"  {label:<24} exact {acc:.3f}   avg passes {avg:5.1f}   {secs:6.1f}s")
    return xf, acc, avg, secs


print(f"\n[fixed: {STEPS} passes]")
results = {}                                 # name -> (filled x, exact match, avg passes, seconds)
results["confidence"] = run("confidence", "confidence")
results["edges-first"] = run("edges-first", "edges")
for name in SCORERS:
    results[name] = run(name, name)
results["oracle"] = run("oracle", "oracle")

if ADAPTIVE:
    pols = [p for p in ADAPTIVE_POLICIES if p == "confidence" or p in SCORERS]
    print(f"\n[adaptive: policies {pols}, cap {MAX_PASSES} passes]")
    for pol in pols:
        for t in THRESHOLDS:
            results[f"{pol} thr={t}"] = run(f"{pol} thr={t}", pol, mode="threshold", threshold=t)
        for bud in BUDGETS:
            results[f"{pol} budget={bud}"] = run(f"{pol} budget={bud}", pol, mode="budget", budget=bud)
    # unforced oracle: commits every correct guess each pass -> fewest passes any policy could need
    # without ever committing a wrong token (when nothing is correct it commits the most confident one)
    results["oracle (adaptive)"] = run("oracle (adaptive)", "oracle", mode="threshold", threshold=1.0)

x = results["confidence"][0]
x_edges = results["edges-first"][0]
x_oracle = results["oracle"][0]
x_learned = {name: results[name][0] for name in SCORERS}

# ---------------------------------------------------------------- meaning-based evaluation
# Exact token match gives 0 for synonyms ("storm" vs "hurricane"). BERTScore compares each filled
# span to the original span using contextual embeddings, so close-in-meaning fills get partial credit.
SEMANTIC_EVAL = True     # set False to skip (BERTScore downloads RoBERTa-large, ~1.4 GB, the first time)
SPAN_CONTEXT = 3         # visible tokens kept on each side of every span when scoring it


def span_texts(filled):
    """Text of every masked run (plus SPAN_CONTEXT visible tokens on each side), in a fixed order,
    so the i-th entry for any method lines up with the i-th entry for the original."""
    m, f = mask.cpu(), filled.cpu()
    out = []
    for b in range(m.shape[0]):
        row = m[b].tolist()
        L, i = len(row), 0
        while i < L:
            if row[i]:
                j = i
                while j < L and row[j]:
                    j += 1
                lo, hi = max(0, i - SPAN_CONTEXT), min(L, j + SPAN_CONTEXT)
                out.append(tok.decode(f[b, lo:hi].tolist()).strip())
                i = j
            else:
                i += 1
    return out


def repetition_rate(filled):
    """Share of masked positions whose token repeats the token right before it ("morning morning")."""
    rep = (filled[:, 1:] == filled[:, :-1]) & mask[:, 1:]
    return (rep.sum() / mask[:, 1:].sum()).item()


x_oneshot = torch.where(mask, guess, targets)            # one-shot fill as a full sequence
methods = {"one-shot": (x_oneshot, one_shot_acc, 1.0, None)}
methods.update(results)

bert_f1 = {}
if SEMANTIC_EVAL:
    try:
        from bert_score import BERTScorer
        bs_device = "cuda" if torch.cuda.is_available() else "cpu"   # BERTScore is unreliable on MPS
        scorer = BERTScorer(lang="en", rescale_with_baseline=True, device=bs_device, batch_size=64)
        refs = span_texts(targets)
        print(f"\nBERTScore over {len(refs)} spans (+{SPAN_CONTEXT} context tokens each side) on {bs_device}...")
        for name, (xf, *_) in methods.items():
            _, _, F1 = scorer.score(span_texts(xf), refs)
            bert_f1[name] = F1.mean().item()
        # floor: each original span compared with a different, unrelated original span
        shuffled = refs[len(refs) // 2:] + refs[:len(refs) // 2]
        _, _, F1 = scorer.score(shuffled, refs)
        bert_f1["(floor: unrelated span)"] = F1.mean().item()
    except ImportError:
        print("\n[skipping BERTScore: run  pip install bert-score]")

print(f"\n{'method':<26}{'passes':>8}{'exact match':>13}{'BERTScore F1':>14}{'repetition':>12}{'seconds':>9}")
for name, (xf, acc, avg_passes, secs) in methods.items():
    bs = f"{bert_f1[name]:.3f}" if name in bert_f1 else "-"
    sec = f"{secs:.1f}" if secs is not None else "-"
    print(f"{name:<26}{avg_passes:>8.1f}{acc:>13.3f}{bs:>14}{repetition_rate(xf):>12.3f}{sec:>9}")
if "(floor: unrelated span)" in bert_f1:
    print(f"{'(floor: unrelated span)':<26}{'-':>8}{'-':>13}{bert_f1['(floor: unrelated span)']:>14.3f}{'-':>12}{'-':>9}")
print(f"{'(original text)':<26}{'-':>8}{'-':>13}{'-':>14}{repetition_rate(targets):>12.3f}{'-':>9}")
print("passes = average forward passes per window (one-shot = 1); fewer passes = faster decoding")

# ---------------------------------------------------------------- eyeball a few examples
N_SHOW = 30           # how many examples to print
show = slice(0, 96)      # first 96 tokens of each (includes the unmasked margin)
for b in range(min(N_SHOW, x.shape[0])):
    print(f"\n================ example {b} ================")
    print("--- masked ---")
    print(" ".join("[M]" if mm else tok.decode([t]).strip()
                   for t, mm in zip(targets[b, show].tolist(), mask[b, show].tolist())))
    print("\n--- filled (confidence) ---")
    print(tok.decode(x[b, show].tolist()))
    print("\n--- filled (edges-first) ---")
    print(tok.decode(x_edges[b, show].tolist()))
    for name, xl in x_learned.items():
        print(f"\n--- filled ({name}) ---")
        print(tok.decode(xl[b, show].tolist()))
    print("\n--- filled (oracle) ---")
    print(tok.decode(x_oracle[b, show].tolist()))
    print("\n--- original ---")
    print(tok.decode(targets[b, show].tolist()))
