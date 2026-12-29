# ================= Stage F: stack transformer blocks into a small GPT, train it like GPT-1/GPT-2 =================
# Run everything:        uv run f_gpt.py              (needs input.txt in the same folder; about 30 minutes on a CPU laptop)
# Run a few experiments: uv run f_gpt.py only=L4,L8   (names are listed in EXPERIMENTS below)
# Quick smoke test:      uv run f_gpt.py steps=50 only=L4

import sys                                    # sys.argv: the words typed after the file name (our little command-line options)
import math                                   # math.cos and math.pi for the cosine learning-rate schedule, math.sqrt for init scaling
import time                                   # to measure how long training and generation take
import torch                                  # the tensor library: arrays of numbers + automatic gradients
import torch.nn as nn                         # building blocks: Module, Linear, Embedding, ModuleList
import torch.nn.functional as F               # plain functions: softmax, cross_entropy, gelu

# ---------------------------------------------------------------- settings in one place
STEPS = 2500                                  # how many training steps (one step = one batch of windows + one weight update)
BATCH = 32                                    # windows per step
BLOCK = 64                                    # context length: how many characters the model sees at once (Stage E used 8)
N_EMBD = 64                                   # numbers per position (Stage E used 32)
N_HEADS = 4                                   # attention heads; head size = 64 / 4 = 16
LR = 3e-3                                     # peak learning rate (the highest the schedule reaches)
WARMUP = 100                                  # steps over which the learning rate climbs linearly from 0 to LR
WEIGHT_DECAY = 0.01                           # GPT-1's L2 weight decay value (shrinks matrix weights a little each step)
EVAL_EVERY = 500                              # print train/validation loss this often
opts = dict(a.split("=") for a in sys.argv[1:])        # turn "steps=50 only=L4" into {"steps": "50", "only": "L4"}
STEPS = int(opts.get("steps", STEPS))                  # let the command line override the number of steps
torch.set_num_threads(int(opts.get("threads", torch.get_num_threads())))   # optionally limit CPU threads (for running two jobs side by side)

# ---------------------------------------------------------------- data (same text and tokenizer as Stages A-E)
with open("input.txt", encoding="utf-8") as f:   # open the Tiny Shakespeare text file
    text = f.read()                              # read all 1,115,394 characters into one string
chars = sorted(set(text))                        # the distinct characters, sorted: our vocabulary
vocab_size = len(chars)                          # how many distinct characters: 65
stoi = {ch: i for i, ch in enumerate(chars)}     # character -> number
itos = {i: ch for ch, i in stoi.items()}         # number -> character
def encode(s): return [stoi[c] for c in s]       # text -> list of numbers
def decode(ids): return "".join(itos[i] for i in ids)   # list of numbers -> text
data = torch.tensor(encode(text))                # the whole text as one long tensor of numbers
n = int(0.9 * len(data))                         # cut point: 90% for training, 10% for validation
train, val = data[:n], data[n:]                  # train on the first part, test on the unseen last part

def get_batch(d, B=BATCH, T=BLOCK):              # cut B random windows of T characters out of data d
    ix = torch.randint(0, len(d) - T - 1, (B,))                # B random start positions
    x = torch.stack([d[i : i + T] for i in ix])                # inputs: T characters each
    y = torch.stack([d[i + 1 : i + T + 1] for i in ix])        # targets: the same text shifted left by one character
    return x, y                                                # both have shape (B, T)

# ---------------------------------------------------------------- the model, piece by piece
class LayerNorm(nn.Module):                      # normalise each position's numbers to mean 0, spread 1 (written by hand in Stage E)
    def __init__(self, dim, eps=1e-5):           # dim = numbers per position
        super().__init__()                       # required Module setup
        self.eps = eps                           # tiny number so we never divide by zero
        self.gamma = nn.Parameter(torch.ones(dim))     # learnable scale, starts at 1
        self.beta = nn.Parameter(torch.zeros(dim))     # learnable shift, starts at 0
    def forward(self, x):                        # x: (B, T, dim)
        mean = x.mean(dim=-1, keepdim=True)                            # average over the last axis: one mean per position
        var = x.var(dim=-1, keepdim=True, unbiased=False)              # variance per position (divide by d, like LayerNorm does)
        return self.gamma * (x - mean) / torch.sqrt(var + self.eps) + self.beta   # normalise, then learnable scale and shift

class Attention(nn.Module):                      # multi-head causal self-attention, now able to remember past keys/values (KV cache)
    def __init__(self, n_embd, n_heads, block_size):
        super().__init__()                       # required Module setup
        self.n_heads = n_heads                                         # number of heads
        self.head_size = n_embd // n_heads                             # numbers per head (64 / 4 = 16)
        self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=False)           # one matrix makes q, k, v for all heads at once
        self.proj = nn.Linear(n_embd, n_embd)                          # mixes the heads back together (this is a "c_proj": output of a residual branch)
        self.register_buffer("mask", torch.tril(torch.ones(block_size, block_size)))   # lower-triangle of ones: who may look at whom

    def forward(self, x, past=None):             # x: (B, T_new, C); past: optional (k, v) from earlier positions
        B, T, C = x.shape                        # batch, number of NEW positions, channels
        q, k, v = self.qkv(x).split(C, dim=2)    # one multiply, then cut into q, k, v
        q = q.view(B, T, self.n_heads, self.head_size).transpose(1, 2)   # (B, heads, T, head_size)
        k = k.view(B, T, self.n_heads, self.head_size).transpose(1, 2)   # same for keys
        v = v.view(B, T, self.n_heads, self.head_size).transpose(1, 2)   # same for values
        t_past = 0 if past is None else past[0].shape[2]                 # how many positions are already remembered
        if past is not None:                                             # if we have a cache:
            k = torch.cat([past[0], k], dim=2)                           # glue the remembered keys in front of the new keys
            v = torch.cat([past[1], v], dim=2)                           # glue the remembered values in front of the new values
        scores = q @ k.transpose(-2, -1) / self.head_size**0.5           # (B, heads, T_new, T_past+T_new): scaled dot products
        m = self.mask[t_past : t_past + T, : t_past + T]                 # the matching piece of the triangle (new rows, all visible columns)
        scores = scores.masked_fill(m == 0, float("-inf"))               # forbidden (future) places get -inf, so softmax gives them 0
        w = F.softmax(scores, dim=-1)                                    # each row becomes weights that sum to 1
        out = (w @ v).transpose(1, 2).contiguous().view(B, T, C)         # mix the values, put the heads side by side again
        return self.proj(out), (k, v)                                    # the attention output, plus keys/values to remember

class MLP(nn.Module):                            # the per-position feed-forward part (Stage E)
    def __init__(self, n_embd):
        super().__init__()                       # required Module setup
        self.fc = nn.Linear(n_embd, 4 * n_embd)  # widen 64 -> 256 numbers
        self.proj = nn.Linear(4 * n_embd, n_embd)   # shrink back 256 -> 64 (also a "c_proj": output of a residual branch)
    def forward(self, x):                        # x: (B, T, n_embd)
        return self.proj(F.gelu(self.fc(x)))     # widen, smooth non-linearity (GELU), shrink

class Block(nn.Module):                          # one pre-norm transformer block (Stage E)
    def __init__(self, n_embd, n_heads, block_size, use_res=True, use_ln=True):
        super().__init__()                       # required Module setup
        self.use_res = use_res                   # switch for the shortcut (used only in the depth experiments)
        self.ln1 = LayerNorm(n_embd) if use_ln else nn.Identity()      # normalise before attention (Identity = do nothing)
        self.attn = Attention(n_embd, n_heads, block_size)             # the attention
        self.ln2 = LayerNorm(n_embd) if use_ln else nn.Identity()      # normalise before the MLP
        self.mlp = MLP(n_embd)                   # the MLP
    def forward(self, x, past=None):             # x: (B, T, n_embd)
        a, kv = self.attn(self.ln1(x), past)     # attention on the normalised input; kv = this layer's keys/values
        x = x + a if self.use_res else a         # add the result onto x (the shortcut), or replace x if the shortcut is off
        m = self.mlp(self.ln2(x))                # MLP on the normalised, attention-updated x
        x = x + m if self.use_res else m         # add back again
        return x, kv                             # new x, plus the keys/values to remember

class GPT(nn.Module):                            # the whole model: embeddings -> N blocks -> final norm -> 65 scores per position
    def __init__(self, n_layer, n_embd=N_EMBD, n_heads=N_HEADS, block_size=BLOCK,
                 tie=True, scaled_init=True, use_res=True, use_ln=True):
        super().__init__()                       # required Module setup
        self.block_size = block_size             # remember the context length
        self.tok = nn.Embedding(vocab_size, n_embd)       # character number -> vector
        self.pos = nn.Embedding(block_size, n_embd)       # position number -> vector (learned, as in GPT-1)
        self.blocks = nn.ModuleList([Block(n_embd, n_heads, block_size, use_res, use_ln) for _ in range(n_layer)])   # N blocks in a row
        self.ln_f = LayerNorm(n_embd) if use_ln else nn.Identity()   # the extra final LayerNorm GPT-2 added
        self.head = nn.Linear(n_embd, vocab_size, bias=False)        # n_embd numbers -> 65 scores
        if tie:                                  # weight tying (Transformer paper 3.4, GPT-1 equation 2):
            self.head.weight = self.tok.weight   # the output layer reuses the embedding table: ONE matrix, used twice
        for mod in self.modules():               # go through every layer inside the model
            if isinstance(mod, (nn.Linear, nn.Embedding)):              # for every weight matrix and embedding table:
                nn.init.normal_(mod.weight, mean=0.0, std=0.02)         # start from small random numbers, std 0.02 (GPT-1/GPT-2)
                if isinstance(mod, nn.Linear) and mod.bias is not None: # and for every bias vector:
                    nn.init.zeros_(mod.bias)                            # start at exactly 0
        if scaled_init:                          # GPT-2's rule for the residual path:
            for blk in self.blocks:              # for each block, shrink the two layers that WRITE onto the shortcut
                for lin in (blk.attn.proj, blk.mlp.proj):               # attention output layer and MLP output layer
                    nn.init.normal_(lin.weight, mean=0.0, std=0.02 / math.sqrt(2 * n_layer))   # 2 additions per block, N blocks

    def forward(self, ids, targets=None, pasts=None):    # ids: (B, T) character numbers
        B, T = ids.shape                         # batch size and number of new positions
        t_past = 0 if pasts is None else pasts[0][0].shape[2]   # positions already in the cache (0 during training)
        h = self.tok(ids) + self.pos(torch.arange(t_past, t_past + T))   # what the character is + where it is (continuing after the cache)
        new_pasts = []                           # collects each layer's keys/values
        for i, blk in enumerate(self.blocks):    # pass through the blocks one after another
            h, kv = blk(h, None if pasts is None else pasts[i])   # each block gets its own layer's cache
            new_pasts.append(kv)                 # remember this layer's keys/values
        logits = self.head(self.ln_f(h))         # normalise, then 65 scores per position
        loss = None if targets is None else F.cross_entropy(logits.view(-1, vocab_size), targets.view(-1))   # average -log(prob of the right character)
        return logits, loss, new_pasts           # scores, loss (if targets were given), cache

    @torch.no_grad()                             # generation needs no gradients
    def generate(self, ids, n_new, cached, greedy=True):   # continue the text in ids (1, T0) by n_new characters
        pasts, inp = None, ids                   # no cache yet; the first input is the whole prompt
        for _ in range(n_new):                   # one new character per loop
            if cached:                           # WITH cache: feed only the newest character, reuse stored keys/values
                logits, _, pasts = self(inp, pasts=pasts)          # past positions are not recomputed
            else:                                # WITHOUT cache: feed the whole text again (last block_size characters)
                logits, _, _ = self(ids[:, -self.block_size :])    # everything is recomputed from scratch
            p = F.softmax(logits[:, -1, :], dim=-1)                # probabilities for the next character
            nxt = p.argmax(dim=-1, keepdim=True) if greedy else torch.multinomial(p, 1)   # pick the best, or sample at random
            ids = torch.cat([ids, nxt], dim=1)                     # append it to the text
            inp = nxt                            # next round (cached) only needs the new character
        return ids                               # prompt + generated characters

# ---------------------------------------------------------------- learning-rate schedule (GPT-1: linear warm-up, then cosine decay to 0)
def lr_at(step, schedule=True):                  # learning rate to use at a given step
    if not schedule:                             # experiment switch: constant rate, no warm-up, no decay
        return LR                                # always the peak value
    if step < WARMUP:                            # warm-up: start tiny, climb straight up
        return LR * (step + 1) / WARMUP          # 1/100 of LR at step 0 ... LR at step 99
    progress = (step - WARMUP) / max(1, STEPS - WARMUP)   # 0 right after warm-up, 1 at the last step
    return LR * 0.5 * (1 + math.cos(math.pi * progress))  # cosine curve from LR down to 0

@torch.no_grad()                                 # no gradients needed to measure loss
def estimate_loss(model):                        # average loss over many random windows, for train and validation
    model.eval()                                 # (our model has no dropout, so this changes nothing, but it is the good habit)
    out = {}                                     # {"train": loss, "val": loss}
    g = torch.get_rng_state()                    # remember the random state so evaluation does not disturb training
    torch.manual_seed(999)                       # same windows every time we evaluate, so numbers are comparable
    for name, d in (("train", train), ("val", val)):          # both splits
        losses = [model(*get_batch(d, 64))[1].item() for _ in range(100)]   # 100 batches of 64 windows, loss over ALL positions
        out[name] = sum(losses) / len(losses)    # mean loss
    torch.set_rng_state(g)                       # restore the random state
    model.train()                                # back to training mode
    return out                                   # both numbers

def run(name, n_layer, schedule=True, **kw):     # build a model, train it, report; kw goes to GPT(...)
    torch.manual_seed(1337)                      # same starting randomness for every experiment (fair comparison)
    model = GPT(n_layer, **kw)                   # the model
    n_params = sum(p.numel() for p in model.parameters())   # parameters() lists each tied weight only once
    decay = [p for p in model.parameters() if p.dim() >= 2]       # matrices and tables: get weight decay
    no_decay = [p for p in model.parameters() if p.dim() < 2]     # biases and LayerNorm vectors: no weight decay
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": WEIGHT_DECAY},
                             {"params": no_decay, "weight_decay": 0.0}], lr=LR, betas=(0.9, 0.95))   # Adam with decoupled weight decay
    t0 = time.time()                             # start the stopwatch
    print(f"--- {name}: layers={n_layer} params={n_params:,} " + " ".join(f"{k}={v}" for k, v in kw.items()) + f" schedule={schedule}", flush=True)
    for step in range(STEPS):                    # the training loop
        for g_ in opt.param_groups:              # set this step's learning rate in both parameter groups
            g_["lr"] = lr_at(step, schedule)
        x, y = get_batch(train)                  # a batch of windows
        _, loss, _ = model(x, y)                 # forward pass: the loss
        if not torch.isfinite(loss):             # if training blew up (NaN or infinity), stop and say so
            print(f"    step {step}: loss is {loss.item()} -> training diverged", flush=True)
            return model, dict(name=name, params=n_params, train=float("nan"), val=float("nan"), secs=time.time() - t0)
        opt.zero_grad(set_to_none=True)          # clear old gradients
        loss.backward()                          # backpropagation: gradient of the loss for every weight
        opt.step()                               # AdamW update
        if step % EVAL_EVERY == 0 or step == STEPS - 1:        # now and then, measure progress
            e = estimate_loss(model)             # train and validation loss
            print(f"    step {step:5d}  lr {lr_at(step, schedule):.5f}  train {e['train']:.4f}  val {e['val']:.4f}", flush=True)
    e = estimate_loss(model)                     # final measurement
    res = dict(name=name, params=n_params, train=e["train"], val=e["val"], secs=time.time() - t0)   # collect the result
    print(f"RESULT {name} params={n_params} train={e['train']:.4f} val={e['val']:.4f} gap={e['val']-e['train']:+.4f} secs={res['secs']:.0f}", flush=True)
    return model, res                            # the trained model and its numbers

# ---------------------------------------------------------------- the experiments
EXPERIMENTS = {                                  # name -> settings
    "L1": dict(n_layer=1),                       # depth 1
    "L2": dict(n_layer=2),                       # depth 2
    "L4": dict(n_layer=4),                       # depth 4: the main model, with the full GPT-1/GPT-2 recipe
    "L8": dict(n_layer=8),                       # depth 8
    "L4_untied": dict(n_layer=4, tie=False),     # main model, but output layer has its own matrix
    "L4_flatinit": dict(n_layer=4, scaled_init=False),   # main model, but without GPT-2's 1/sqrt(2N) residual init
    "L4_constlr": dict(n_layer=4, schedule=False),       # main model, but constant learning rate (no warm-up, no cosine)
    "L8_nores": dict(n_layer=8, use_res=False),  # depth 8 without shortcuts
    "L8_noln": dict(n_layer=8, use_ln=False),    # depth 8 without LayerNorm
}
wanted = opts.get("only", ",".join(EXPERIMENTS)).split(",")   # which experiments to run (default: all)
results, main_model = [], None                   # collected numbers; the trained main model for the extra checks
for name in wanted:                              # run each wanted experiment
    model, res = run(name, **EXPERIMENTS[name])  # train it
    results.append(res)                          # keep the numbers
    if name == "L4":                             # keep the main model for generation and KV-cache checks
        main_model = model

print("\nSUMMARY (loss averaged over all 64 positions of random windows; lower is better)")   # the table
print(f"{'name':12s} {'params':>9s} {'train':>8s} {'val':>8s} {'secs':>6s}")                  # header
for r in results:                                # one line per experiment
    print(f"{r['name']:12s} {r['params']:9,d} {r['train']:8.4f} {r['val']:8.4f} {r['secs']:6.0f}")

# ---------------------------------------------------------------- extra checks on the trained main model
if main_model is not None:                       # only if the main model was trained in this run
    m = main_model.eval()                        # evaluation mode
    print("\ntied weights share memory:", m.head.weight.data_ptr() == m.tok.weight.data_ptr())   # True = one matrix used twice
    torch.manual_seed(7)                         # repeatable sampling
    prompt = torch.tensor([encode("ROMEO:\n")])  # a prompt in the style of the data
    sample = m.generate(prompt, 300, cached=False, greedy=False)    # 300 random-sampled characters (no cache; crops to the last 64)
    print("\n--- sample (temperature 1, random sampling) ---\n" + decode(sample[0].tolist()))
    # --- KV cache: same answers, less work
    n_new = BLOCK - prompt.shape[1]              # generate until the context is full (positions are learned only up to 64)
    slow = m.generate(prompt, n_new, cached=False)   # greedy, everything recomputed each step
    fast = m.generate(prompt, n_new, cached=True)    # greedy, with the KV cache
    print("\nKV cache gives the identical text:", slow.tolist() == fast.tolist())          # must be True
    with torch.no_grad():                        # compare the raw scores at the last position
        full_logits, _, _ = m(fast[:, :-1])      # all positions at once, no cache
        _, _, pasts = m(fast[:, :-2])            # cache built from everything except the last 2 characters
        step_logits, _, _ = m(fast[:, -2:-1], pasts=pasts)    # feed the next character with the cache
    print("largest score difference, cache vs no cache: %.2e" % (full_logits[:, -1] - step_logits[:, -1]).abs().max().item())
    def timed(cached, reps=20):                  # average seconds to generate n_new characters
        t = time.time()                          # start
        for _ in range(reps):                    # repeat to smooth out noise
            m.generate(prompt, n_new, cached=cached)
        return (time.time() - t) / reps          # seconds per generation
    t_slow, t_fast = timed(False), timed(True)   # measure both
    work_slow = sum(range(prompt.shape[1], BLOCK))      # characters pushed through the network without cache: 7+8+...+63
    work_fast = prompt.shape[1] + n_new - 1             # with cache: the prompt once, then one character per step
    print(f"no cache: {t_slow*1000:.0f} ms, {work_slow} character-forwards | cache: {t_fast*1000:.0f} ms, {work_fast} character-forwards")
    per_tok = 2 * len(m.blocks) * N_EMBD * 4     # bytes of cache per character: keys + values, every layer, 4 bytes per float
    print(f"KV cache size: {per_tok} bytes per character, {per_tok*BLOCK/1024:.0f} KB for a full {BLOCK}-character context")
