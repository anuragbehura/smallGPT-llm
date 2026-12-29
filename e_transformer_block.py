# ================= Stage E: one full transformer block =================
# Run with:  uv run e_transformer_block.py     (needs input.txt in the same folder)

import torch                              # the tensor library: arrays of numbers + automatic gradients
import torch.nn as nn                     # building blocks: Module (a layer with parameters), Linear, Embedding...
import torch.nn.functional as F           # plain functions: softmax, cross_entropy, gelu... (no parameters inside)
import time                               # to measure how long training takes

# ---- same data + tokenizer as the earlier stages ----
with open("input.txt", encoding="utf-8") as f:   # open the Tiny Shakespeare text file
    text = f.read()                              # read the whole file into one string (1,115,394 characters)
chars = sorted(set(text))                        # the distinct characters, sorted: our vocabulary
vocab_size = len(chars)                          # how many distinct characters: 65
stoi = {ch: i for i, ch in enumerate(chars)}     # character -> number
itos = {i: ch for ch, i in stoi.items()}         # number -> character
def encode(s): return [stoi[c] for c in s]       # text -> list of numbers
def decode(ids): return "".join(itos[i] for i in ids)   # list of numbers -> text

data = torch.tensor(encode(text))                # the whole book as one tensor of numbers
n = int(0.9 * len(data))                         # cut point: 90% train, 10% validation
train, val = data[:n], data[n:]                  # train on the first part, test on the unseen last part
print(vocab_size, len(train), len(val))          # sanity check: 65 1003854 111540

# ---------- Piece 1: LayerNorm, written by hand ----------
# Problem it solves: as numbers pass through many layers, their size can drift (get huge or tiny),
# which makes training unstable. LayerNorm rescales EACH POSITION's vector to mean 0 and spread 1,
# then lets the model learn its own scale (gamma) and shift (beta).
# Math for one vector x with d numbers:  xhat = (x - mean(x)) / sqrt(var(x) + eps);  out = gamma*xhat + beta

class LayerNorm(nn.Module):                      # nn.Module = a layer that owns learnable parameters
    def __init__(self, dim, eps=1e-5):           # dim = how many numbers per position (n_embd)
        super().__init__()                       # required: sets up the Module machinery
        self.eps = eps                           # tiny number added so we never divide by zero
        self.gamma = nn.Parameter(torch.ones(dim))    # learnable scale, starts at 1 (do nothing)
        self.beta = nn.Parameter(torch.zeros(dim))    # learnable shift, starts at 0 (do nothing)

    def forward(self, x):                        # x has shape (B, T, dim): batch, position, numbers
        mean = x.mean(dim=-1, keepdim=True)      # average over the LAST axis only: one mean per position
        var = x.var(dim=-1, keepdim=True, unbiased=False)   # spread (variance) per position; divide by d, not d-1
        xhat = (x - mean) / torch.sqrt(var + self.eps)      # subtract mean, divide by standard deviation
        return self.gamma * xhat + self.beta     # give the model back control of scale and shift

torch.manual_seed(42)                            # make the random numbers repeatable
x = torch.randn(2, 3, 8) * 5 + 3                 # fake data: 2 texts, 3 positions, 8 numbers; mean ~3, spread ~5
ln = LayerNorm(8)                                # a LayerNorm for vectors of 8 numbers
y = ln(x)                                        # normalise
print("before: mean %.2f  std %.2f" % (x.mean(-1).mean().item(), x.std(-1, unbiased=False).mean().item()))   # about 3 and 5 (std with unbiased=False = divide by d, as LayerNorm does)
print("after : mean %.4f  std %.4f" % (y.mean(-1).mean().item(), y.std(-1, unbiased=False).mean().item()))   # about 0 and 1
print("same as PyTorch's own:", torch.allclose(y, F.layer_norm(x, (8,)), atol=1e-5))          # check our code is right

# ---------- Piece 2: why a residual connection? ----------
# A residual connection means:  out = x + f(x)   instead of   out = f(x).
# The "x +" is a shortcut: the signal (and the gradient on the way back) can skip f entirely.
# Test: stack `depth` layers, then measure how strongly the OUTPUT reacts to the INPUT.
# If this number collapses to ~0, the first layers can never learn (their gradient is ~0).

def input_sensitivity(depth, residual):
    torch.manual_seed(0)                                         # same random weights for both versions
    Ws = [torch.randn(32, 32) / 32**0.5 * 0.5 for _ in range(depth)]   # one weight matrix per layer, smallish
    x = torch.randn(1, 32, requires_grad=True)                   # one input vector; ask torch to track its gradient
    h = x                                                        # h = the running signal
    for W in Ws:                                                 # go through the layers one by one
        f = torch.tanh(h @ W)                                    # the layer's own work: matrix multiply + tanh
        h = h + f if residual else f                             # with the shortcut we ADD f to h; without it we replace h
    h.sum().backward()                                           # backprop from the output (sum = any simple scalar)
    return x.grad.norm().item()                                  # size of d(output)/d(input): how alive the path is

print("depth   plain       residual")                            # table header
for depth in (1, 5, 10, 30, 60):                                 # try shallow to deep
    print(f"{depth:5d}   {input_sensitivity(depth, False):.2e}   {input_sensitivity(depth, True):.2e}")

# ---------- Piece 3: multi-head attention ----------
# Stage D had ONE head. Here we split the n_embd numbers into n_heads groups; each head does its own
# attention (its own q, k, v), so different heads can look for different things. Then the heads'
# results are glued back together and mixed by one more matrix (proj).
# Math per head h:  out_h = softmax( q_h k_h^T / sqrt(head_size) + mask ) v_h ;  output = concat(out_1..out_H) W_proj

class MultiHeadAttention(nn.Module):
    def __init__(self, n_embd, n_heads, block_size):
        super().__init__()                                       # set up the Module
        assert n_embd % n_heads == 0                             # the channels must split evenly across heads
        self.n_heads = n_heads                                   # remember how many heads
        self.head_size = n_embd // n_heads                       # numbers per head (32 / 4 = 8)
        self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=False)     # ONE matrix that makes q, k and v for ALL heads at once (x @ W)
        self.proj = nn.Linear(n_embd, n_embd)                    # mixes the concatenated heads back into n_embd numbers
        self.register_buffer("mask", torch.tril(torch.ones(block_size, block_size)))   # lower-triangle of 1s; a buffer = saved but not learned

    def forward(self, x):                                        # x: (B, T, C) = batch, positions, channels
        B, T, C = x.shape                                        # unpack the shape
        q, k, v = self.qkv(x).split(C, dim=2)                    # one multiply, then cut the 3C channels into q, k, v of C each
        # reshape (B,T,C) -> (B, n_heads, T, head_size): the channels become n_heads groups of head_size
        q = q.view(B, T, self.n_heads, self.head_size).transpose(1, 2)   # view splits channels; transpose moves heads before T
        k = k.view(B, T, self.n_heads, self.head_size).transpose(1, 2)   # same for the keys
        v = v.view(B, T, self.n_heads, self.head_size).transpose(1, 2)   # same for the values
        scores = q @ k.transpose(-2, -1) / self.head_size**0.5   # (B,nh,T,T): every head's query-key dot products, scaled
        scores = scores.masked_fill(self.mask[:T, :T] == 0, float("-inf"))   # the future gets -inf so softmax gives it weight 0
        w = F.softmax(scores, dim=-1)                            # each row becomes weights that sum to 1
        out = w @ v                                              # (B,nh,T,head_size): weighted mix of values, per head
        out = out.transpose(1, 2).contiguous().view(B, T, C)     # put heads back next to each other: concatenate
        return self.proj(out), w                                 # mix the heads; also return the weights so we can look at them

# ---- check: the "all heads at once" trick equals looping over heads one by one ----
torch.manual_seed(42)                                            # repeatable
mha = MultiHeadAttention(n_embd=32, n_heads=4, block_size=8)     # 4 heads of 8 numbers each
x = torch.randn(1, 8, 32)                                        # one fake text of 8 positions
_, w_all = mha(x)                                                # weights from the batched version: (1, 4, 8, 8)
Wq, Wk, Wv = mha.qkv.weight.split(32, dim=0)                     # the q, k, v matrices (nn.Linear stores W as (out, in))
ok = True                                                        # will turn False if any head disagrees
for h in range(4):                                               # loop over the heads the slow way
    s = slice(h * 8, (h + 1) * 8)                                # which 8 channels belong to head h
    qh, kh = x @ Wq[s].T, x @ Wk[s].T                            # this head's own q and k: (1, 8, 8)
    sc = (qh @ kh.transpose(-2, -1) / 8**0.5).masked_fill(torch.tril(torch.ones(8, 8)) == 0, float("-inf"))   # scores + mask
    ok = ok and torch.allclose(F.softmax(sc, -1), w_all[:, h], atol=1e-6)    # same weights as the batched code?
print("batched heads == loop over heads:", ok)
print("attention parameters:", sum(p.numel() for p in mha.parameters()))     # 32*96 + (32*32+32) = 4128

# ---------- Piece 4: the MLP (feed-forward) ----------
# Attention MOVES information between positions but only averages it. The MLP then COMPUTES on each
# position separately: widen to 4x the numbers, apply a nonlinearity (GELU), shrink back.
# Math per position:  out = W2 * gelu(W1 * x + b1) + b2     (the same idea as Stage C's hidden layer)

class MLP(nn.Module):
    def __init__(self, n_embd):
        super().__init__()                                       # set up the Module
        self.net = nn.Sequential(                                # run these layers one after another
            nn.Linear(n_embd, 4 * n_embd),                       # widen: 32 -> 128 numbers (room to compute features)
            nn.GELU(),                                           # smooth nonlinearity (like tanh in Stage C; modern models use GELU/SwiGLU)
            nn.Linear(4 * n_embd, n_embd),                       # shrink back: 128 -> 32 so it can be added to the shortcut
        )

    def forward(self, x):                                        # x: (B, T, n_embd)
        return self.net(x)                                       # applied to every position independently

mlp = MLP(32)                                                    # an MLP for 32-number positions
print("MLP parameters:", sum(p.numel() for p in mlp.parameters()))   # 32*128+128 + 128*32+32 = 8352
print("shape in -> out:", tuple(torch.randn(2, 8, 32).shape), "->", tuple(mlp(torch.randn(2, 8, 32)).shape))   # shape is unchanged

# ---------- Piece 5: the block, the model, training ----------
# One transformer block (pre-norm version, used by GPT-2 and most modern models):
#     x = x + Attention( LayerNorm(x) )     # communicate between positions
#     x = x + MLP( LayerNorm(x) )           # compute inside each position
# The two switches use_res / use_ln exist only so we can switch them off in Piece 7 and see what they do.

class Block(nn.Module):
    def __init__(self, n_embd, n_heads, block_size, use_res=True, use_ln=True):
        super().__init__()                                       # set up the Module
        self.use_res = use_res                                   # remember the shortcut switch
        self.ln1 = LayerNorm(n_embd) if use_ln else nn.Identity()   # normalise before attention (Identity = do nothing)
        self.attn = MultiHeadAttention(n_embd, n_heads, block_size) # the attention from Piece 3
        self.ln2 = LayerNorm(n_embd) if use_ln else nn.Identity()   # normalise before the MLP
        self.mlp = MLP(n_embd)                                   # the MLP from Piece 4

    def forward(self, x):                                        # x: (B, T, n_embd)
        a, w = self.attn(self.ln1(x))                            # attention on the normalised input; keep weights for inspection
        x = x + a if self.use_res else a                         # add the result back onto x (the shortcut)
        m = self.mlp(self.ln2(x))                                # MLP on the normalised, attention-updated x
        x = x + m if self.use_res else m                         # add back again
        return x, w                                              # new x, plus attention weights

class GPT(nn.Module):
    def __init__(self, block_size=8, n_embd=32, n_heads=4, use_res=True, use_ln=True):
        super().__init__()                                       # set up the Module
        self.tok = nn.Embedding(vocab_size, n_embd)              # character number -> vector (Stage C's table C)
        self.pos = nn.Embedding(block_size, n_embd)              # position number -> vector (Stage D's pos_emb)
        self.block = Block(n_embd, n_heads, block_size, use_res, use_ln)   # ONE transformer block (Stage F will stack many)
        self.ln_f = LayerNorm(n_embd) if use_ln else nn.Identity()         # final normalisation before reading out
        self.head = nn.Linear(n_embd, vocab_size)                # n_embd numbers -> 65 logits (one per character)

    def forward(self, ids, return_w=False):                      # ids: (B, T) character numbers
        B, T = ids.shape                                         # batch size, number of positions
        h = self.tok(ids) + self.pos(torch.arange(T))            # what the character is + where it is: (B, T, n_embd)
        h, w = self.block(h)                                     # the transformer block
        logits = self.head(self.ln_f(h))                         # normalise, then turn into 65 scores per position
        return (logits, w) if return_w else logits              # logits are the model's answer; w only for looking

def get_batch(d, block_size, B):                                 # same as Stage D
    ix = torch.randint(0, len(d) - block_size - 1, (B,))         # B random start points
    xb = torch.stack([d[i : i + block_size] for i in ix])        # inputs: block_size characters each
    yb = torch.stack([d[i + 1 : i + block_size + 1] for i in ix])  # targets: the same text shifted by one
    return xb, yb

@torch.no_grad()                                                 # no gradients needed when only measuring
def evaluate(model, block_size):
    w = val.unfold(0, block_size + 1, 1)                         # every window of block_size+1 characters in the validation text
    xv, yv = w[:, :-1], w[:, -1]                                 # input = first block_size, answer = the last one
    total = 0.0                                                  # running sum of losses
    for i in range(0, len(xv), 5000):                            # go through the windows in chunks of 5000 (all at once needs too much memory)
        logits = model(xv[i : i + 5000])[:, -1, :]               # prediction at the LAST position only: same test as Stages C and D
        total += F.cross_entropy(logits, yv[i : i + 5000], reduction="sum").item()   # add up (not average) this chunk's losses
    last = total / len(xv)                                       # divide by the number of windows to get the average loss
    xb, yb = get_batch(val, block_size, 20000)                   # 20,000 random validation windows
    allpos = 0.0                                                 # running sum again
    for i in range(0, 20000, 5000):                              # chunks of 5000 again
        lg = model(xb[i : i + 5000]).reshape(-1, vocab_size)     # logits for every position of the chunk
        allpos += F.cross_entropy(lg, yb[i : i + 5000].reshape(-1), reduction="sum").item()   # add up the losses
    return last, allpos / (20000 * block_size)                   # average loss over ALL positions

def run(block_size=8, n_embd=32, n_heads=4, use_res=True, use_ln=True, steps=20000, lr=3e-3, seed=42, quiet=False):
    torch.manual_seed(seed)                                      # repeatable runs
    model = GPT(block_size, n_embd, n_heads, use_res, use_ln)    # build the model
    opt = torch.optim.Adam(model.parameters(), lr=lr)            # Adam updates every learnable parameter
    for step in range(1, steps + 1):                             # training loop
        xb, yb = get_batch(train, block_size, 128)               # 128 random windows
        loss = F.cross_entropy(model(xb).reshape(-1, vocab_size), yb.reshape(-1))   # next-character loss at every position
        opt.zero_grad()                                          # clear last step's gradients
        loss.backward()                                          # compute new gradients (backpropagation)
        opt.step()                                               # move every parameter a little downhill
        if step == int(steps * 0.75):                            # after 75% of training...
            for g in opt.param_groups: g["lr"] = lr / 10         # ...lower the learning rate 10x to settle
        if not quiet and (step == 1 or step % 2500 == 0):        # print progress now and then
            print(step, round(loss.item(), 4))
    return model

t0 = time.time()                                                 # start the stopwatch
model = run()                                                    # train the baseline: 4 heads, residual on, layernorm on
print("parameters:", sum(p.numel() for p in model.parameters()))     # total learnable numbers
last, allpos = evaluate(model, 8)                                # score on unseen text
print("val (full 8-char window, same test as Stage C/D):", round(last, 4))
print("val (average over all positions)               :", round(allpos, 4))
print("seconds:", round(time.time() - t0))

# ---------- Piece 6: what do the 4 heads look at, and what does it write? ----------
@torch.no_grad()                                                 # inspection only: no gradients
def show_heads(s):
    ids = torch.tensor([encode(s)])                              # the text as numbers, shape (1, T)
    _, w = model(ids, return_w=True)                             # w: (1, n_heads, T, T) attention weights
    print("last character", repr(s[-1]), "attends to:")           # the last position predicts what comes next
    print("        " + "".join(f"{repr(c):>6}" for c in s))      # column labels: the characters it can look at
    for h in range(w.shape[1]):                                  # one row per head
        print(f"head {h}  " + "".join(f"{w[0, h, -1, j].item():6.2f}" for j in range(len(s))))   # its weights on each character

show_heads("the king")                                           # look at a short phrase

@torch.no_grad()
def generate(n, block_size=8):
    ctx = [stoi["\n"]]                                           # start from a single newline character
    out = []                                                     # generated characters
    for _ in range(n):                                           # one character per loop
        x = torch.tensor([ctx[-block_size:]])                    # only the last 8 characters (the position table has 8 rows)
        p = torch.softmax(model(x)[0, -1], dim=0)                # logits at the last position -> probabilities
        ix = torch.multinomial(p, 1).item()                      # roll a die weighted by those probabilities
        ctx.append(ix); out.append(itos[ix])                     # remember it and record it
    return "".join(out)                                          # join into text

torch.manual_seed(42)                                            # repeatable dice
print(generate(400))                                             # 400 characters of new "Shakespeare"

# ---------- Piece 7: experiments (one run each, 20,000 steps; this takes the longest) ----------
for name, kw in [                                                # (label, settings that differ from the baseline)
    ("baseline: 4 heads, residual, layernorm", dict()),
    ("1 head of 32 numbers", dict(n_heads=1)),
    ("8 heads of 4 numbers", dict(n_heads=8)),
    ("no residual connections", dict(use_res=False)),
    ("no layernorm", dict(use_ln=False)),
    ("block_size 32", dict(block_size=32)),
]:
    m = run(quiet=True, **kw)                                    # train this variant silently
    bs = kw.get("block_size", 8)                                 # its window length
    last, allpos = evaluate(m, bs)                               # score it
    print(f"{name:40s} params {sum(p.numel() for p in m.parameters()):6d}  val {last:.4f}")
