import torch
import torch.nn.functional as F

# same data + tokenizer as before
with open("input.txt", encoding="utf-8") as f:
    text = f.read()
chars = sorted(set(text))
vocab_size = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for ch, i in stoi.items()}
def encode(s): return [stoi[c] for c in s]
def decode(ids): return "".join(itos[i] for i in ids)

data = torch.tensor(encode(text))
n = int(0.9 * len(data))
train, val = data[:n], data[n:]
print(vocab_size, len(train), len(val))

# Piece 1: "look back and average" three ways
torch.manual_seed(42)
T = 4
x = torch.randn(T, 2)                  # 4 positions, 2 numbers each

# way 1: a loop. Position t = average of positions 0..t
avg1 = torch.stack([x[: t + 1].mean(0) for t in range(T)])

# way 2: one matrix multiply with a lower-triangular matrix
tril = torch.tril(torch.ones(T, T))
w2 = tril / tril.sum(1, keepdim=True)
avg2 = w2 @ x

# way 3: start from scores, hide the future with -inf, then softmax
scores = torch.zeros(T, T)
scores = scores.masked_fill(tril == 0, float("-inf"))
w3 = F.softmax(scores, dim=-1)
avg3 = w3 @ x

print(w3)
print(torch.allclose(avg1, avg2), torch.allclose(avg1, avg3))

# Piece 2: one attention head, with random weights, to see the shapes
torch.manual_seed(42)
block_size, n_embd, head_size = 8, 32, 32

tok_emb = torch.randn(vocab_size, n_embd)       # what the character is
pos_emb = torch.randn(block_size, n_embd)       # where it is
Wq = torch.randn(n_embd, head_size) / n_embd**0.5
Wk = torch.randn(n_embd, head_size) / n_embd**0.5
Wv = torch.randn(n_embd, head_size) / n_embd**0.5

def attention(ids):                             # ids: (B, T) character IDs
    B, T = ids.shape
    h = tok_emb[ids] + pos_emb[:T]              # (B, T, n_embd)
    q, k, v = h @ Wq, h @ Wk, h @ Wv            # each (B, T, head_size)
    scores = q @ k.transpose(-2, -1) / head_size**0.5   # (B, T, T)
    mask = torch.tril(torch.ones(T, T))
    scores = scores.masked_fill(mask == 0, float("-inf"))
    w = F.softmax(scores, dim=-1)               # each row sums to 1
    return w @ v, w                             # (B, T, head_size), (B, T, T)

ids = torch.tensor([encode("To be, o")])
out, w = attention(ids)
print(out.shape, w.shape)
print(w[0].round(decimals=2))
print(w[0].sum(1))

# why divide by sqrt(head_size)?
q = torch.randn(1000, 64); k = torch.randn(1000, 64)
raw = (q * k).sum(1)
print("variance of q.k  :", round(raw.var().item(), 1))
print("after / sqrt(64) :", round((raw / 64**0.5).var().item(), 2))
s = torch.randn(8) * 8                           # scores with a large spread
print("softmax, big scores  :", F.softmax(s, 0).max().item().__round__(3))
print("softmax, scaled down :", F.softmax(s / 8, 0).max().item().__round__(3))

# Piece 3: the model (embeddings + one head + output layer) and training
import time

def make_model(block_size=8, n_embd=32, head_size=32, use_pos=True, seed=42):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g)
    P = dict(
        tok=r(vocab_size, n_embd),
        pos=r(block_size, n_embd),
        Wq=r(n_embd, head_size) / n_embd**0.5,
        Wk=r(n_embd, head_size) / n_embd**0.5,
        Wv=r(n_embd, head_size) / n_embd**0.5,
        Wo=r(head_size, vocab_size) * 0.1,
        bo=torch.zeros(vocab_size),
    )
    if not use_pos:
        del P["pos"]                           # not used, so not counted
    for p in P.values():
        p.requires_grad = True

    def forward(ids, return_w=False):          # ids: (B, T)
        B, T = ids.shape
        h = P["tok"][ids]
        if use_pos:
            h = h + P["pos"][:T]
        q, k, v = h @ P["Wq"], h @ P["Wk"], h @ P["Wv"]
        s = q @ k.transpose(-2, -1) / head_size**0.5
        s = s.masked_fill(torch.tril(torch.ones(T, T)) == 0, float("-inf"))
        w = F.softmax(s, dim=-1)
        logits = (w @ v) @ P["Wo"] + P["bo"]   # (B, T, vocab)
        return (logits, w) if return_w else logits
    return P, forward

def get_batch(d, block_size, B):
    ix = torch.randint(0, len(d) - block_size - 1, (B,))
    xb = torch.stack([d[i : i + block_size] for i in ix])
    yb = torch.stack([d[i + 1 : i + block_size + 1] for i in ix])
    return xb, yb          # target at every position = next character

@torch.no_grad()
def evaluate(forward, block_size):
    # same test as Stage C: predict the character after a FULL window
    w = val.unfold(0, block_size + 1, 1)
    xv, yv = w[:, :-1], w[:, -1]
    logits = forward(xv)[:, -1, :]
    last = F.cross_entropy(logits, yv).item()
    xb, yb = get_batch(val, block_size, 20000)
    allpos = F.cross_entropy(forward(xb).reshape(-1, vocab_size), yb.reshape(-1)).item()
    return last, allpos

def run(block_size=8, n_embd=32, head_size=32, use_pos=True, steps=20000, seed=42, quiet=False):
    torch.manual_seed(seed)
    P, forward = make_model(block_size, n_embd, head_size, use_pos, seed)
    opt = torch.optim.Adam(P.values(), lr=0.01)
    for step in range(1, steps + 1):
        xb, yb = get_batch(train, block_size, 128)
        loss = F.cross_entropy(forward(xb).reshape(-1, vocab_size), yb.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        if step == int(steps * 0.75):
            for g in opt.param_groups: g["lr"] = 0.001
        if not quiet and (step == 1 or step % 2500 == 0):
            print(step, round(loss.item(), 4))
    return P, forward

t0 = time.time()
P, forward = run()
print("parameters:", sum(p.numel() for p in P.values()))
last, allpos = evaluate(forward, 8)
print("val (full 8-char window, same test as Stage C):", round(last, 4))
print("val (average over all positions)             :", round(allpos, 4))
print("seconds:", round(time.time() - t0))

# Piece 4: what did the head learn to look at? and generate text
@torch.no_grad()
def show_attention(s):
    ids = torch.tensor([encode(s)])
    _, w = forward(ids, return_w=True)
    w = w[0]
    print("      " + "".join(f"{repr(c):>6}" for c in s))
    for t, c in enumerate(s):
        print(f"{repr(c):>5} " + "".join(f"{w[t, j].item():6.2f}" if j <= t else "     ." for j in range(len(s))))

show_attention("the king")

@torch.no_grad()
def generate(n, block_size=8):
    ctx = [stoi["\n"]]
    out = []
    for _ in range(n):
        x = torch.tensor([ctx[-block_size:]])      # at most the last 8 characters
        p = torch.softmax(forward(x)[0, -1], dim=0)
        ix = torch.multinomial(p, 1).item()
        ctx.append(ix); out.append(itos[ix])
    return "".join(out)

torch.manual_seed(42)
print(generate(400))

# Piece 5: experiments (one run each, 20,000 steps)
for name, kw in [
    ("baseline: block 8, head 32, positions on", dict()),
    ("no position embedding", dict(use_pos=False)),
    ("block 16 (the MLP got worse here)", dict(block_size=16)),
    ("block 32", dict(block_size=32)),
    ("head_size 8", dict(head_size=8)),
    ("head_size 64", dict(head_size=64)),
]:
    P_, f_ = run(quiet=True, **kw)
    bs = kw.get("block_size", 8)
    last, allpos = evaluate(f_, bs)
    print(f"{name:42s} params {sum(p.numel() for p in P_.values()):6d}  val {last:.4f}")

# Piece 6: the KV cache. Generate one character at a time, but only compute
# the NEW character's key and value; keep the old ones in a cache.
@torch.no_grad()
def step_with_cache(ch, pos, cache):
    h = P["tok"][ch] + P["pos"][pos]                  # (n_embd,)
    q, k, v = h @ P["Wq"], h @ P["Wk"], h @ P["Wv"]   # (head_size,) each
    cache["k"].append(k); cache["v"].append(v)        # the cache grows by one
    K, V = torch.stack(cache["k"]), torch.stack(cache["v"])   # (t+1, head_size)
    w = torch.softmax(K @ q / K.shape[1] ** 0.5, dim=0)       # no mask needed:
    return (w @ V) @ P["Wo"] + P["bo"]                        # the future is not cached

s = "the king"
ids = encode(s)
cache = {"k": [], "v": []}
for pos, ch in enumerate(ids):
    logits_cached = step_with_cache(ch, pos, cache)

logits_full = forward(torch.tensor([ids]))[0, -1]
print("same answer as recomputing everything:", torch.allclose(logits_cached, logits_full, atol=1e-5))
bytes_per_token = 2 * P["Wk"].shape[1] * 4            # key + value, 32-bit floats
print("cache per token:", bytes_per_token, "bytes")
print("cache for 8 tokens:", 8 * bytes_per_token, "bytes")
