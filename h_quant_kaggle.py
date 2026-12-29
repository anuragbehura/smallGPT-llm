# ================= Stage H for Kaggle (GPU): quantization of the trained Stage F GPT =================
# Each block that starts with "# %%" is ONE notebook cell. Run the cells from top to bottom.
# Cell 1 = settings + data (as in Stage F). Cell 2 = the Stage F model (plus a switch to quantize the KV cache) and training.
# Cell 3 = the quantizers. Cell 4 = train/load the model + the weight sweep. Cell 5 = outliers + sensitivity. Cell 6 = KV-cache quantization.
# Everything here is "fake quantization": numbers are rounded to b bits and read back as floats, so we measure the LOSS effect exactly;
# the memory sizes are counted by formula, and no speed is measured (that needs real integer kernels).

# %% ---------------- CELL 1: imports, settings, device, data (same as Stage F)
import os                                     # os.walk: to search Kaggle's input folders for input.txt
import math                                   # math.cos and math.pi for the cosine learning-rate schedule, math.sqrt for init scaling
import time                                   # to measure how long training and generation take
import torch                                  # the tensor library: arrays of numbers + automatic gradients
import torch.nn as nn                         # building blocks: Module, Linear, Embedding, ModuleList
import torch.nn.functional as F               # plain functions: softmax, cross_entropy, gelu

STEPS = 2500                                  # how many training steps (one step = one batch of windows + one weight update)
BATCH = 32                                    # windows per step (try 128 or 256 on the GPU for more speed; results then differ from the CPU runs)
BLOCK = 64                                    # context length: how many characters the model sees at once
N_EMBD = 64                                   # numbers per position
N_HEADS = 4                                   # attention heads; head size = 64 / 4 = 16
LR = 3e-3                                     # peak learning rate (the highest the schedule reaches)
WARMUP = 100                                  # steps over which the learning rate climbs linearly from 0 to LR
WEIGHT_DECAY = 0.01                           # GPT-1's L2 weight decay value
EVAL_EVERY = 500                              # print train/validation loss this often

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")   # use the first GPU if PyTorch can see one, otherwise the CPU
print("device:", device, "|", torch.cuda.get_device_name(0) if device.type == "cuda" else "no GPU found (check Settings > Accelerator)")   # tell us which one we got

def sync():                                   # GPU work is asynchronous: wait until it is really finished (needed for honest timings)
    if device.type == "cuda":                 # only relevant on a GPU
        torch.cuda.synchronize()              # block until all queued GPU work is done

def find_text():                              # locate input.txt: Kaggle puts uploaded datasets under /kaggle/input/<dataset-name>/
    if os.path.exists("input.txt"):           # first: is it already in the working folder?
        return "input.txt"                    # yes, use it
    for root, dirs, files in os.walk("/kaggle/input"):        # otherwise look through every dataset attached to this notebook
        if "input.txt" in files:              # found a file with the right name
            return os.path.join(root, "input.txt")            # return its full path
    raise FileNotFoundError("input.txt not found: attach your dataset via the right-hand panel (Input > Add Input)")   # explain what to do

with open(find_text(), encoding="utf-8") as f:   # open the Tiny Shakespeare text file
    text = f.read()                              # read all 1,115,394 characters into one string
chars = sorted(set(text))                        # the distinct characters, sorted: our vocabulary
vocab_size = len(chars)                          # how many distinct characters: 65
stoi = {ch: i for i, ch in enumerate(chars)}     # character -> number
itos = {i: ch for ch, i in stoi.items()}         # number -> character
def encode(s): return [stoi[c] for c in s]       # text -> list of numbers
def decode(ids): return "".join(itos[i] for i in ids)   # list of numbers -> text
data = torch.tensor(encode(text), device=device) # the whole text as one long tensor of numbers, stored ON THE GPU
n = int(0.9 * len(data))                         # cut point: 90% for training, 10% for validation
train, val = data[:n], data[n:]                  # train on the first part, test on the unseen last part
print("characters:", len(data), "| vocabulary:", vocab_size)   # sanity check: 1115394 and 65

def get_batch(d, B=None, T=None):                # cut B random windows of T characters out of data d, all on the GPU
    B = BATCH if B is None else B                # default batch size
    T = BLOCK if T is None else T                # default window length
    ix = torch.randint(0, len(d) - T - 1, (B,)).to(d.device)   # B random start positions (drawn on the CPU like before, then moved)
    idx = ix.unsqueeze(1) + torch.arange(T, device=d.device)   # (B, T) table of positions: start + 0, start + 1, ..., start + T-1
    return d[idx], d[idx + 1]                    # inputs, and targets = the same text shifted left by one character; both (B, T)


# %% ---------------- CELL 2: the Stage F model (one change: Attention can quantize its keys/values) and training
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

KVQ = None                                       # KV-cache quantization switch used in cell 6: None = off, or dict(bits=, k_mode=, v_mode=, group=)

def kv_fake_quant(x, bits, mode, G):             # simulate storing x (B, heads, T, head_size) with `bits` bits, then reading it back
    B, H, T, D = x.shape                         # batch, heads, positions, numbers per head
    if mode == "token":                          # per-token: each (position, head) vector gets its OWN scale, over its D numbers
        lo = x.amin(dim=-1, keepdim=True)        # smallest number of each vector
        hi = x.amax(dim=-1, keepdim=True)        # largest number of each vector
        xg = x                                   # no regrouping needed
    else:                                        # per-channel (KIVI keys): each channel gets its own scale over a GROUP of G positions
        xg = x.reshape(B, H, T // G, G, D)      # split the T positions into T/G groups of G positions
        lo = xg.amin(dim=3, keepdim=True)        # smallest number of each channel inside each group
        hi = xg.amax(dim=3, keepdim=True)        # largest number of each channel inside each group
    levels = 2 ** bits - 1                       # a b-bit number can take 2^b values: 0 ... levels
    scale = (hi - lo).clamp(min=1e-8) / levels   # width of one step (never zero)
    q = ((xg - lo) / scale).round().clamp(0, levels)   # the stored integers (0 ... levels)
    return (q * scale + lo).reshape(B, H, T, D)  # read back: integer x step + offset (asymmetric quantization with a zero point)

class Attention(nn.Module):                      # multi-head causal self-attention, able to remember past keys/values (KV cache)
    def __init__(self, n_embd, n_heads, block_size):
        super().__init__()                       # required Module setup
        self.n_heads = n_heads                                         # number of heads
        self.head_size = n_embd // n_heads                             # numbers per head (64 / 4 = 16)
        self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=False)           # one matrix makes q, k, v for all heads at once
        self.proj = nn.Linear(n_embd, n_embd)                          # mixes the heads back together (output of a residual branch)
        self.register_buffer("mask", torch.tril(torch.ones(block_size, block_size)))   # lower-triangle of ones; a buffer moves to the GPU with .to(device)

    def forward(self, x, past=None):             # x: (B, T_new, C); past: optional (k, v) from earlier positions
        B, T, C = x.shape                        # batch, number of NEW positions, channels
        q, k, v = self.qkv(x).split(C, dim=2)    # one multiply, then cut into q, k, v
        q = q.view(B, T, self.n_heads, self.head_size).transpose(1, 2)   # (B, heads, T, head_size)
        k = k.view(B, T, self.n_heads, self.head_size).transpose(1, 2)   # same for keys
        v = v.view(B, T, self.n_heads, self.head_size).transpose(1, 2)   # same for values
        t_past = 0 if past is None else past[0].shape[2]                 # how many positions are already remembered
        if KVQ is not None and past is None:                             # experiment: simulate a quantized KV cache (only in the full-window pass)
            return self.forward_kvq(q, k, v, B, T, C), (k, v)            # use the quantized path; the cache part is not used here
        if past is not None:                                             # if we have a cache:
            k = torch.cat([past[0], k], dim=2)                           # glue the remembered keys in front of the new keys
            v = torch.cat([past[1], v], dim=2)                           # glue the remembered values in front of the new values
        scores = q @ k.transpose(-2, -1) / self.head_size**0.5           # (B, heads, T_new, T_past+T_new): scaled dot products
        m = self.mask[t_past : t_past + T, : t_past + T]                 # the matching piece of the triangle (new rows, all visible columns)
        scores = scores.masked_fill(m == 0, float("-inf"))               # forbidden (future) places get -inf, so softmax gives them 0
        w = F.softmax(scores, dim=-1)                                    # each row becomes weights that sum to 1
        out = (w @ v).transpose(1, 2).contiguous().view(B, T, C)         # mix the values, put the heads side by side again
        return self.proj(out), (k, v)                                    # the attention output, plus keys/values to remember

    def forward_kvq(self, q, k, v, B, T, C):     # attention where keys and values are read back from a quantized cache
        bits, G = KVQ["bits"], KVQ["group"]      # how many bits, and the number of positions per group for per-channel mode
        kq = kv_fake_quant(k, bits, KVQ["k_mode"], G)   # keys as they would be stored (quantized, then read back)
        vq = kv_fake_quant(v, bits, KVQ["v_mode"], G)   # values as they would be stored
        t = torch.arange(T, device=q.device)     # position numbers 0 ... T-1
        sealed = (t[None, :] // G) < (t[:, None] // G)  # [query t, key j] True when key j lies in an EARLIER group than the query: that group is complete, so it was quantized
        ones = torch.ones_like(sealed)           # per-token quantization needs no waiting: every key/value is stored quantized at once
        wait = KVQ.get("resid", False)           # control switch (cell 7): True = per-token mode ALSO keeps the newest positions exact, like per-channel mode must
        sk = ones if (KVQ["k_mode"] == "token" and not wait) else sealed   # which keys the query reads in quantized form
        sv = ones if (KVQ["v_mode"] == "token" and not wait) else sealed   # which values the query reads in quantized form
        scores_fp = q @ k.transpose(-2, -1)      # scores with the original keys (used for the newest, not yet sealed group)
        scores_q = q @ kq.transpose(-2, -1)      # scores with the quantized keys
        scores = torch.where(sk, scores_q, scores_fp) / self.head_size**0.5   # pick per (query, key) pair, then scale as always
        scores = scores.masked_fill(self.mask[:T, :T] == 0, float("-inf"))    # causal mask: no looking at the future
        w = F.softmax(scores, dim=-1)            # attention weights
        out = (w * sv) @ vq + (w * (~sv)) @ v    # values: quantized ones where sealed, original ones for the newest group
        return self.proj(out.transpose(1, 2).contiguous().view(B, T, C))   # merge the heads, apply the output layer

class MLP(nn.Module):                            # the per-position feed-forward part
    def __init__(self, n_embd):
        super().__init__()                       # required Module setup
        self.fc = nn.Linear(n_embd, 4 * n_embd)  # widen 64 -> 256 numbers
        self.proj = nn.Linear(4 * n_embd, n_embd)   # shrink back 256 -> 64 (output of a residual branch)
    def forward(self, x):                        # x: (B, T, n_embd)
        return self.proj(F.gelu(self.fc(x)))     # widen, smooth non-linearity (GELU), shrink

class Block(nn.Module):                          # one pre-norm transformer block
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
    def __init__(self, n_layer, n_embd=None, n_heads=None, block_size=None,
                 tie=True, scaled_init=True, use_res=True, use_ln=True):
        super().__init__()                       # required Module setup
        n_embd = N_EMBD if n_embd is None else n_embd            # default width from the settings cell
        n_heads = N_HEADS if n_heads is None else n_heads        # default number of heads
        block_size = BLOCK if block_size is None else block_size # default context length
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
        pos = torch.arange(t_past, t_past + T, device=ids.device)   # position numbers, created on the SAME device as the input
        h = self.tok(ids) + self.pos(pos)        # what the character is + where it is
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

def lr_at(step, schedule=True):                  # learning rate to use at a given step (GPT-1: linear warm-up, then cosine decay to 0)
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
    g = torch.get_rng_state()                    # remember the CPU random state so evaluation does not disturb training
    torch.manual_seed(999)                       # same windows every time we evaluate, so numbers are comparable
    for name, d in (("train", train), ("val", val)):          # both splits
        losses = [model(*get_batch(d, 64))[1].item() for _ in range(100)]   # 100 batches of 64 windows, loss over ALL positions
        out[name] = sum(losses) / len(losses)    # mean loss
    torch.set_rng_state(g)                       # restore the random state
    model.train()                                # back to training mode
    return out                                   # both numbers

def run(name, n_layer, schedule=True, **kw):     # build a model, train it, report; kw goes to GPT(...)
    torch.manual_seed(1337)                      # same starting randomness for every experiment (fair comparison)
    model = GPT(n_layer, **kw).to(device)        # build the model, then move all its weights (and the mask) to the GPU
    n_params = sum(p.numel() for p in model.parameters())   # parameters() lists each tied weight only once
    decay = [p for p in model.parameters() if p.dim() >= 2]       # matrices and tables: get weight decay
    no_decay = [p for p in model.parameters() if p.dim() < 2]     # biases and LayerNorm vectors: no weight decay
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": WEIGHT_DECAY},
                             {"params": no_decay, "weight_decay": 0.0}], lr=LR, betas=(0.9, 0.95))   # Adam with decoupled weight decay
    sync(); t0 = time.time()                     # start the stopwatch (after any pending GPU work)
    print(f"--- {name}: layers={n_layer} params={n_params:,} " + " ".join(f"{k}={v}" for k, v in kw.items()) + f" schedule={schedule}", flush=True)
    for step in range(STEPS):                    # the training loop
        for g_ in opt.param_groups:              # set this step's learning rate in both parameter groups
            g_["lr"] = lr_at(step, schedule)
        x, y = get_batch(train)                  # a batch of windows (already on the GPU)
        _, loss, _ = model(x, y)                 # forward pass: the loss
        if not torch.isfinite(loss):             # if training blew up (NaN or infinity), stop and say so
            print(f"    step {step}: loss is {loss.item()} -> training diverged", flush=True)
            sync(); return model, dict(name=name, params=n_params, train=float("nan"), val=float("nan"), secs=time.time() - t0)
        opt.zero_grad(set_to_none=True)          # clear old gradients
        loss.backward()                          # backpropagation: gradient of the loss for every weight
        opt.step()                               # AdamW update
        if step % EVAL_EVERY == 0 or step == STEPS - 1:        # now and then, measure progress
            e = estimate_loss(model)             # train and validation loss
            print(f"    step {step:5d}  lr {lr_at(step, schedule):.5f}  train {e['train']:.4f}  val {e['val']:.4f}", flush=True)
    e = estimate_loss(model)                     # final measurement
    sync(); res = dict(name=name, params=n_params, train=e["train"], val=e["val"], secs=time.time() - t0)   # collect the result
    print(f"RESULT {name} params={n_params} train={e['train']:.4f} val={e['val']:.4f} gap={e['val']-e['train']:+.4f} secs={res['secs']:.0f}", flush=True)
    return model, res                            # the trained model and its numbers


CKPT = "stageH_L4.pt"                            # file where the trained model is saved, so later runs skip the 38 s of training

def get_trained():                               # return the trained Stage F main model (4 blocks), training it only if no saved copy exists
    if os.path.exists(CKPT):                     # a saved copy from an earlier run of this notebook?
        m = GPT(4).to(device)                    # build an empty model of the same shape
        m.load_state_dict(torch.load(CKPT, map_location=device))   # fill it with the saved numbers
        print("loaded", CKPT); return m.eval()   # ready to use
    m, _ = run("L4", 4)                          # otherwise train it exactly like Stage F (same seed: should end at val 1.7371)
    torch.save(m.state_dict(), CKPT)             # save the numbers for next time
    return m.eval()                              # ready to use

# %% ---------------- CELL 3: the weight quantizers, the size count, and the outlier statistics
import copy                                      # copy.deepcopy: quantize a COPY, keep the original model untouched

def fake_quant_weight(w, bits, mode, group=32, outlier=0.0):   # round a weight matrix to `bits` bits and read it back as floats ("fake quantization")
    qmax = 2 ** (bits - 1) - 1                   # largest integer: 127 for 8 bits, 7 for 4 bits, 3 for 3 bits, 1 for 2 bits (symmetric: -qmax ... +qmax)
    keep = None                                  # will mark outlier weights that stay untouched
    if outlier > 0:                              # LLM.int8-style idea: leave the largest few weights in full precision
        thr = torch.quantile(w.abs().flatten().float(), 1 - outlier)   # the size above which a weight counts as an outlier
        keep = w.abs() > thr                     # True for the outliers
        w_in = w.masked_fill(keep, 0.0)          # temporarily zero them so they do not stretch the scale
    else:                                        # no outlier handling
        w_in = w                                 # use the weights as they are
    if mode == "tensor":                         # ONE scale for the whole matrix
        amax = w_in.abs().max()                  # the biggest weight decides the step size
        ws = w_in
    elif mode == "row":                          # one scale per output row (= per output channel)
        amax = w_in.abs().amax(dim=1, keepdim=True)   # biggest weight in each row
        ws = w_in
    else:                                        # "group": one scale per `group` consecutive inputs of every row
        o, i = w_in.shape                        # rows (outputs) and columns (inputs)
        assert i % group == 0, f"input size {i} is not a multiple of group {group}"   # groups must tile the row exactly
        ws = w_in.reshape(o, i // group, group)  # (rows, groups per row, group size)
        amax = ws.abs().amax(dim=2, keepdim=True)   # biggest weight in each group
    scale = amax.clamp(min=1e-12) / qmax         # step size: the biggest weight maps to the integer qmax
    q = (ws / scale).round().clamp(-qmax, qmax)  # the stored integers
    deq = (q * scale).reshape(w.shape)           # read back as floats: integer x step
    return torch.where(keep, w, deq) if keep is not None else deq   # outliers keep their exact value

def quantize_model(model, bits, mode, group=32, outlier=0.0, only=None):   # return a quantized COPY; `only` = word that the tensor name must contain
    mq = copy.deepcopy(model)                    # keep the original intact (deepcopy keeps the tied output layer tied)
    with torch.no_grad():                        # no gradients: we only overwrite numbers
        for name, p in mq.named_parameters():    # every parameter once (the tied matrix appears once, as tok.weight)
            if p.dim() == 2 and (only is None or only in name):   # matrices and tables only; biases and LayerNorm vectors stay float
                p.copy_(fake_quant_weight(p, bits, mode, group, outlier))   # overwrite with the round-trip values
    return mq.eval()                             # ready to evaluate

def size_kb(model, bits, mode, group=32, outlier=0.0):   # how many kilobytes the quantized weights would take (scales are stored as 16-bit numbers)
    total = 0.0                                  # bits counted so far
    for name, p in model.named_parameters():     # every parameter once
        if p.dim() == 2:                         # quantized matrices
            o, i = p.shape                       # rows and columns
            n = p.numel()                        # number of weights
            scales = 1 if mode == "tensor" else (o if mode == "row" else o * (i // group))   # how many scales we must store
            total += n * bits + scales * 16 + n * outlier * 32   # b bits per weight + 16 bits per scale + 32 bits per kept outlier (16 value + 16 index)
        else:                                    # biases and LayerNorm vectors stay 32-bit floats
            total += p.numel() * 32              # 32 bits each
    return total / 8 / 1024                      # bits -> bytes -> kilobytes

def fp32_kb(model):                              # the size of the original model in 32-bit floats
    return sum(p.numel() for p in model.parameters()) * 4 / 1024   # 4 bytes per parameter

def weight_stats(model):                         # for every matrix: how heavy-tailed is it? (biggest weight in units of the standard deviation)
    print(f"{'tensor':28s} {'shape':>12s} {'std':>8s} {'absmax':>8s} {'absmax/std':>11s}")   # header
    for name, p in model.named_parameters():     # every parameter once
        if p.dim() == 2:                         # matrices and tables
            s = p.std().item(); a = p.abs().max().item()   # spread and biggest size
            print(f"{name:28s} {str(tuple(p.shape)):>12s} {s:8.4f} {a:8.4f} {a / s:11.1f}")   # one line per tensor

# %% ---------------- CELL 4: train (or load) the model, then sweep bits x granularity for the weights
model = get_trained()                            # the Stage F main model; the first run trains for ~40 s on a T4 and saves stageH_L4.pt
base = estimate_loss(model)                      # full-precision loss, the reference for everything below
print(f"FP32 baseline: train {base['train']:.4f}  val {base['val']:.4f}  size {fp32_kb(model):.1f} KB")   # expect val 1.7371
weight_stats(model)                              # the tail statistics (outliers) of every matrix
print("\nWEIGHT QUANTIZATION (round to nearest; val = validation loss; d = change against FP32; KB = size with scales)")   # sweep header
print(f"{'bits':>4s} {'mode':>9s} {'KB':>7s} {'x smaller':>9s} {'train':>8s} {'val':>8s} {'d val':>8s}")   # columns
sweep = []                                       # collected rows
for bits in (8, 6, 5, 4, 3, 2):                  # from nearly free to extreme
    for mode, group in (("tensor", 0), ("row", 0), ("group", 32)):   # one scale for all, one per row, one per 32 inputs
        mq = quantize_model(model, bits, mode, group or 32)   # quantize a copy
        e = estimate_loss(mq)                    # measure it with exactly the same evaluation batches as the baseline
        kb = size_kb(model, bits, mode, group or 32)   # size
        name = mode if mode != "group" else "group32"  # label
        sweep.append((bits, name, kb, e["train"], e["val"]))   # keep it
        print(f"{bits:4d} {name:>9s} {kb:7.1f} {fp32_kb(model) / kb:9.1f} {e['train']:8.4f} {e['val']:8.4f} {e['val'] - base['val']:+8.4f}", flush=True)   # one line per setting

# %% ---------------- CELL 5: outliers, and which weights are the most sensitive
print("DO OUTLIERS MATTER? (4-bit and 3-bit, one scale per row; the largest X% of weights in each matrix are kept exact)")   # first question
print(f"{'bits':>4s} {'outliers kept':>14s} {'KB':>7s} {'val':>8s} {'d val':>8s}")   # columns
for bits in (4, 3):                              # two bit widths
    for frac in (0.0, 0.005, 0.01, 0.02):        # keep 0%, 0.5%, 1%, 2% of the weights exact
        mq = quantize_model(model, bits, "row", outlier=frac)   # quantize a copy
        e = estimate_loss(mq)                    # measure
        print(f"{bits:4d} {100 * frac:13.1f}% {size_kb(model, bits, 'row', outlier=frac):7.1f} {e['val']:8.4f} {e['val'] - base['val']:+8.4f}", flush=True)   # one line
print("\nWHICH WEIGHTS ARE MOST SENSITIVE? (only that kind of matrix is quantized, to 3 bits, one scale per row; all others stay FP32)")   # second question
print(f"{'tensor kind':14s} {'weights':>8s} {'val':>8s} {'d val':>8s}")   # columns
for kind in ("tok.weight", "pos.weight", "attn.qkv", "attn.proj", "mlp.fc", "mlp.proj"):   # the six kinds of matrix (tok.weight is also the output layer, tied)
    mq = quantize_model(model, 3, "row", only=kind)   # quantize only this kind, in all blocks
    n_w = sum(p.numel() for nm, p in model.named_parameters() if p.dim() == 2 and kind in nm)   # how many weights that is
    e = estimate_loss(mq)                        # measure
    print(f"{kind:14s} {n_w:8d} {e['val']:8.4f} {e['val'] - base['val']:+8.4f}", flush=True)   # one line

# %% ---------------- CELL 6: quantize the KV cache (keys and values), per-token versus per-channel
KVQ = None                                       # make sure the switch is off
e0 = estimate_loss(model)                        # re-measure with the switch off: must equal the baseline exactly
print(f"switch off: val {e0['val']:.4f} (baseline {base['val']:.4f})")   # sanity check of the new code path
G = 16                                           # positions per group for per-channel mode (the newest <16 positions stay full precision, as in KIVI's residual window)
print("\nKV-CACHE QUANTIZATION (asymmetric min/max; one 16-position window per group; weights stay FP32)")   # header
print(f"{'bits':>4s} {'keys':>8s} {'values':>8s} {'eff. bits':>9s} {'bytes/char':>10s} {'val':>8s} {'d val':>8s}")   # columns
for bits in (8, 4, 3, 2):                        # bit widths
    for k_mode, v_mode in (("token", "token"), ("channel", "token"), ("token", "channel"), ("channel", "channel")):   # all four combinations of quantization direction
        KVQ = dict(bits=bits, k_mode=k_mode, v_mode=v_mode, group=G)   # switch the quantized KV path on
        e = estimate_loss(model)                 # measure the loss with the quantized keys/values
        eff = bits + 32 / 16                     # bits per stored number including a 16-bit scale and a 16-bit offset per group of 16 numbers
        per_char = 4 * 2 * 64 * eff / 8          # 4 layers x (keys + values) x 64 numbers x bits / 8 bytes (FP32 would be 2048)
        print(f"{bits:4d} {k_mode:>8s} {v_mode:>8s} {eff:9.1f} {per_char:10.0f} {e['val']:8.4f} {e['val'] - base['val']:+8.4f}", flush=True)   # one line
KVQ = None                                       # switch off again

# %% ---------------- CELL 7: control experiment: give per-token mode the same exact "newest 16 positions" window, and count the real memory
# Why: in cell 6 the per-channel modes read the newest (not yet complete) group of 16 positions in full precision, per-token mode did not.
# So "channel beats token" there mixes two effects: the direction of the scales AND the exact window. Here all four variants use the same exact window.
# (Safety: the first run of this cell gave exactly the cell-6 numbers because the model object still used the OLD attention code.
#  So this cell now installs the new code into the model's own class, and then PROVES the control switch has an effect before it measures anything.)
def forward_kvq_new(self, q, k, v, B, T, C):     # the attention-with-quantized-cache method, now with the control switch (same as cell 2)
    bits, G = KVQ["bits"], KVQ["group"]          # how many bits, and the number of positions per group
    kq = kv_fake_quant(k, bits, KVQ["k_mode"], G)   # keys as they would be stored (quantized, then read back)
    vq = kv_fake_quant(v, bits, KVQ["v_mode"], G)   # values as they would be stored
    t = torch.arange(T, device=q.device)         # position numbers 0 ... T-1
    sealed = (t[None, :] // G) < (t[:, None] // G)  # [query t, key j] True when key j lies in an EARLIER group than the query (that group is complete)
    ones = torch.ones_like(sealed)               # "every key/value is read quantized"
    wait = KVQ.get("resid", False)               # control switch: True = per-token mode ALSO keeps the newest group exact
    sk = ones if (KVQ["k_mode"] == "token" and not wait) else sealed   # which keys the query reads quantized
    sv = ones if (KVQ["v_mode"] == "token" and not wait) else sealed   # which values the query reads quantized
    scores_fp = q @ k.transpose(-2, -1)          # scores with the original keys
    scores_q = q @ kq.transpose(-2, -1)          # scores with the quantized keys
    scores = torch.where(sk, scores_q, scores_fp) / self.head_size**0.5   # pick per (query, key) pair, then scale
    scores = scores.masked_fill(self.mask[:T, :T] == 0, float("-inf"))    # causal mask
    w = F.softmax(scores, dim=-1)                # attention weights
    out = (w * sv) @ vq + (w * (~sv)) @ v        # quantized values where sealed, original values for the newest group
    return self.proj(out.transpose(1, 2).contiguous().view(B, T, C))   # merge the heads, apply the output layer
type(model.blocks[0].attn).forward_kvq = forward_kvq_new   # install it into the class that the model's attention layers really belong to
xc, _ = get_batch(val, 8)                        # a small batch for the proof
KVQ = dict(bits=2, k_mode="token", v_mode="token", group=16, resid=False); a = model(xc)[0]   # per-token, no exact window
KVQ = dict(bits=2, k_mode="token", v_mode="token", group=16, resid=True); b = model(xc)[0]    # per-token, with the exact window
diff = (a - b).abs().max().item()                # how different are the two outputs?
print(f"control switch effect (max logit difference, must be > 0): {diff:.6f}")   # proof line
assert diff > 0, "the resid switch has no effect: re-run cells 1-3, then run the first lines of cell 4 to reload the model, then this cell"   # stop if not
G = 16                                           # positions per group
print("CONTROL: all four variants keep the newest group exact (so the only difference is the direction of the scales)")   # header
print(f"{'bits':>4s} {'keys':>8s} {'values':>8s} {'val':>8s} {'d val':>8s} {'cache bytes (64 pos.)':>22s}")   # columns
for bits in (4, 3, 2):                           # bit widths
    for k_mode, v_mode in (("token", "token"), ("channel", "token"), ("token", "channel"), ("channel", "channel")):   # four direction combinations
        KVQ = dict(bits=bits, k_mode=k_mode, v_mode=v_mode, group=G, resid=True)   # quantized KV path, with the exact window for every variant
        e = estimate_loss(model)                 # measure
        per_tensor = 48 * 4 * 64 * (bits + 2) / 8 + 16 * 4 * 64 * 4   # keys (or values): 48 sealed positions at (bits+2) bits + 16 exact positions in 32-bit floats, 4 layers x 64 numbers each
        print(f"{bits:4d} {k_mode:>8s} {v_mode:>8s} {e['val']:8.4f} {e['val'] - base['val']:+8.4f} {2 * per_tensor:22,.0f}", flush=True)   # keys + values
print("reference: FP32 cache of 64 positions =", f"{64 * 2048:,}", "bytes;  per-token with no exact window at 8/4/3/2 bits =",
      ", ".join(f"{4096 * (b_ + 2):,}" for b_ in (8, 4, 3, 2)), "bytes")   # what cell 6's per-token rows really cost
KVQ = None                                       # switch off again
