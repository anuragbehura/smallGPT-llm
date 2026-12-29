# ================= Stage G for Kaggle (GPU): Mixture of Experts in a small GPT =================
# Same structure as Stage F: each block that starts with "# %%" is ONE notebook cell. Run the cells from top to bottom.
# Cell 1 = settings + data (identical to Stage F). Cell 2 = the model (the new MoE layer lives here). Cell 3 = experiment list + runner.
# Cell 4 trains the experiments you list. Cell 5 = the KV-cache check on an MoE model. Cell 6 = what do the experts specialise in?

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

# %% ---------------- CELL 2: the model, now with a Mixture-of-Experts layer that can replace the MLP in every block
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

class Attention(nn.Module):                      # multi-head causal self-attention with KV cache (unchanged from Stage F)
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
        if past is not None:                                             # if we have a cache:
            k = torch.cat([past[0], k], dim=2)                           # glue the remembered keys in front of the new keys
            v = torch.cat([past[1], v], dim=2)                           # glue the remembered values in front of the new values
        scores = q @ k.transpose(-2, -1) / self.head_size**0.5           # (B, heads, T_new, T_past+T_new): scaled dot products
        m = self.mask[t_past : t_past + T, : t_past + T]                 # the matching piece of the triangle
        scores = scores.masked_fill(m == 0, float("-inf"))               # forbidden (future) places get -inf, so softmax gives them 0
        w = F.softmax(scores, dim=-1)                                    # each row becomes weights that sum to 1
        out = (w @ v).transpose(1, 2).contiguous().view(B, T, C)         # mix the values, put the heads side by side again
        return self.proj(out), (k, v)                                    # the attention output, plus keys/values to remember

class MLP(nn.Module):                            # the ordinary (dense) feed-forward part; also used as ONE EXPERT inside the MoE layer
    def __init__(self, n_embd, hidden=None):
        super().__init__()                       # required Module setup
        hidden = 4 * n_embd if hidden is None else hidden   # inner width: 4x by default (256), smaller for experts
        self.fc = nn.Linear(n_embd, hidden)      # widen n_embd -> hidden numbers
        self.proj = nn.Linear(hidden, n_embd)    # shrink back hidden -> n_embd (output of a residual branch)
        self.aux = 0.0                           # a dense MLP has no balancing loss (keeps the interface the same as MoE)
    def forward(self, x):                        # x: (B, T, n_embd)
        return self.proj(F.gelu(self.fc(x)))     # widen, smooth non-linearity (GELU), shrink
    def out_layers(self):                        # the layers that write onto the shortcut (they get the GPT-2 scaled initialisation)
        return [self.proj]                       # just one
    def n_active(self):                          # parameters used for every token
        return sum(p.numel() for p in self.parameters())   # all of them: a dense layer uses everything

class MoE(nn.Module):                            # Mixture of Experts: many small MLPs + a router that picks k of them for each character
    def __init__(self, n_embd, n_experts=8, k=2, hidden=128, n_shared=0, shared_hidden=0,
                 router="softmax", balance="none", alpha=0.01, gamma=0.01):
        super().__init__()                       # required Module setup
        self.E, self.k = n_experts, k            # how many experts exist, how many each character uses
        self.router_type = router                # "softmax" (classic) or "sigmoid" (DeepSeek-V3 style) scores
        self.balance = balance                   # "none", "aux" (Switch loss) or "bias" (DeepSeek-V3 loss-free balancing)
        self.alpha, self.gamma = alpha, gamma    # strength of the aux loss; step size of the bias update
        self.router = nn.Linear(n_embd, n_experts, bias=False)          # the router: one score per expert, from the character's vector
        self.experts = nn.ModuleList([MLP(n_embd, hidden) for _ in range(n_experts)])   # the routed experts: small MLPs of width `hidden`
        self.shared = MLP(n_embd, shared_hidden) if n_shared > 0 else None   # optional shared expert: used by EVERY character (DeepSeekMoE)
        self.register_buffer("bias", torch.zeros(n_experts))           # selection bias for loss-free balancing: saved, but NOT learned by gradients
        self.load = torch.full((n_experts,), 1.0 / n_experts)          # share of assignments each expert got in the last forward pass
        self.aux = 0.0                           # the balancing loss of the last forward pass (0 unless balance == "aux" and training)

    def forward(self, x):                        # x: (B, T, C)
        B, T, C = x.shape                        # batch, positions, channels
        flat = x.reshape(-1, C)                  # treat every character position as an independent token: (N, C), N = B*T
        N = flat.shape[0]                        # number of tokens
        logits = self.router(flat)               # (N, E): the router's raw score for every token and expert
        scores = logits.softmax(-1) if self.router_type == "softmax" else logits.sigmoid()   # turn raw scores into affinities
        pick = scores + self.bias if self.balance == "bias" else scores   # what we RANK experts by (the bias only influences the ranking)
        idx = pick.topk(self.k, dim=-1).indices  # (N, k): the k best experts for each token
        gate = scores.gather(1, idx)             # (N, k): the UNBIASED affinity of the chosen experts: these become the mixing weights
        gate = gate / gate.sum(-1, keepdim=True) # normalise among the chosen experts so the weights sum to 1 (DeepSeek-V3, Mixtral)
        out = torch.zeros_like(flat)             # the layer's output, filled expert by expert
        for e in range(self.E):                  # go through the experts one at a time
            hit = idx == e                       # (N, k) True where expert e was chosen
            tok = hit.any(-1).nonzero(as_tuple=True)[0]   # indices of the tokens that chose expert e (an expert is chosen at most once per token)
            if tok.numel() == 0:                 # nobody chose this expert in this batch: skip it
                continue                         # (it also receives no gradient this step)
            w = (gate * hit)[tok].sum(-1, keepdim=True)   # (n_e, 1): the mixing weight of expert e for each of its tokens
            out.index_add_(0, tok, self.experts[e](flat[tok]) * w)   # run ONLY those tokens through expert e, scale, add into the output rows
        counts = torch.bincount(idx.reshape(-1), minlength=self.E).float()   # how many (token, slot) assignments each expert got
        self.load = (counts / (N * self.k)).detach()   # as a share that sums to 1 (ideal: 1/E each); detached: no gradient
        if self.training and self.balance == "aux":    # Switch-Transformer balancing loss, only while training
            P = scores.mean(0)                   # (E,) average router probability per expert (this part HAS gradients)
            self.aux = self.alpha * self.E * (self.load * P).sum()   # alpha * E * sum_i f_i * P_i  (f_i = self.load: share actually dispatched)
        else:                                    # otherwise no balancing loss
            self.aux = 0.0                       # nothing to add to the loss
        if self.shared is not None:              # DeepSeekMoE: the shared expert sees every token, no router, no gate
            out = out + self.shared(flat)        # add its output on top
        return out.view(B, T, C)                 # back to (B, T, C)

    @torch.no_grad()                             # a bookkeeping step, not part of the gradient computation
    def update_balance(self):                    # DeepSeek-V3 loss-free balancing: call once after every optimiser step
        if self.balance == "bias":               # only for the loss-free variant
            self.bias += self.gamma * torch.sign(1.0 / self.E - self.load)   # overloaded expert (load > ideal): bias down; underloaded: bias up

    def out_layers(self):                        # layers that write onto the shortcut: every expert's output layer (and the shared one)
        outs = [e.proj for e in self.experts]    # all routed experts
        return outs + ([self.shared.proj] if self.shared is not None else [])   # plus the shared expert if there is one
    def n_active(self):                          # parameters used for ONE token: router + k experts + shared expert
        per_expert = sum(p.numel() for p in self.experts[0].parameters())   # size of one routed expert
        shared = sum(p.numel() for p in self.shared.parameters()) if self.shared is not None else 0   # size of the shared expert
        return sum(p.numel() for p in self.router.parameters()) + self.k * per_expert + shared   # router + the k chosen experts + shared

class Block(nn.Module):                          # one pre-norm transformer block; the feed-forward part is a dense MLP or an MoE layer
    def __init__(self, n_embd, n_heads, block_size, moe=None):
        super().__init__()                       # required Module setup
        self.ln1 = LayerNorm(n_embd)             # normalise before attention
        self.attn = Attention(n_embd, n_heads, block_size)             # the attention
        self.ln2 = LayerNorm(n_embd)             # normalise before the feed-forward part
        self.mlp = MoE(n_embd, **moe) if moe else MLP(n_embd)          # MoE if settings were given, otherwise the ordinary MLP
    def forward(self, x, past=None):             # x: (B, T, n_embd)
        a, kv = self.attn(self.ln1(x), past)     # attention on the normalised input; kv = this layer's keys/values
        x = x + a                                # add onto the shortcut
        x = x + self.mlp(self.ln2(x))            # feed-forward (dense or MoE) on the normalised x, add onto the shortcut
        return x, kv                             # new x, plus the keys/values to remember

class GPT(nn.Module):                            # the whole model (as in Stage F, without the depth-ablation switches)
    def __init__(self, n_layer, n_embd=None, n_heads=None, block_size=None, moe=None):
        super().__init__()                       # required Module setup
        n_embd = N_EMBD if n_embd is None else n_embd            # default width from the settings cell
        n_heads = N_HEADS if n_heads is None else n_heads        # default number of heads
        block_size = BLOCK if block_size is None else block_size # default context length
        self.block_size = block_size             # remember the context length
        self.tok = nn.Embedding(vocab_size, n_embd)       # character number -> vector
        self.pos = nn.Embedding(block_size, n_embd)       # position number -> vector (learned)
        self.blocks = nn.ModuleList([Block(n_embd, n_heads, block_size, moe) for _ in range(n_layer)])   # N blocks in a row
        self.ln_f = LayerNorm(n_embd)            # the final LayerNorm
        self.head = nn.Linear(n_embd, vocab_size, bias=False)        # n_embd numbers -> 65 scores
        self.head.weight = self.tok.weight       # weight tying: the output layer reuses the embedding table
        self.aux = 0.0                           # the balancing loss of the last forward pass, averaged over the MoE layers
        for mod in self.modules():               # go through every layer inside the model
            if isinstance(mod, (nn.Linear, nn.Embedding)):              # for every weight matrix and embedding table:
                nn.init.normal_(mod.weight, mean=0.0, std=0.02)         # start from small random numbers, std 0.02 (GPT-1/GPT-2)
                if isinstance(mod, nn.Linear) and mod.bias is not None: # and for every bias vector:
                    nn.init.zeros_(mod.bias)                            # start at exactly 0
        for blk in self.blocks:                  # GPT-2 residual scaling: shrink every layer that WRITES onto the shortcut
            for lin in [blk.attn.proj] + blk.mlp.out_layers():          # attention output layer + the feed-forward output layer(s)
                nn.init.normal_(lin.weight, mean=0.0, std=0.02 / math.sqrt(2 * n_layer))   # 2 additions per block, N blocks

    def n_active(self):                          # parameters used for ONE token (equals the total for a dense model)
        total = sum(p.numel() for p in self.parameters())               # every parameter (a tied weight is counted once)
        saved = sum(sum(p.numel() for p in b.mlp.parameters()) - b.mlp.n_active() for b in self.blocks)   # what each feed-forward layer does NOT use
        return total - saved                     # total minus the idle expert parameters

    def forward(self, ids, targets=None, pasts=None):    # ids: (B, T) character numbers
        B, T = ids.shape                         # batch size and number of new positions
        t_past = 0 if pasts is None else pasts[0][0].shape[2]   # positions already in the cache (0 during training)
        pos = torch.arange(t_past, t_past + T, device=ids.device)   # position numbers, on the SAME device as the input
        h = self.tok(ids) + self.pos(pos)        # what the character is + where it is
        new_pasts = []                           # collects each layer's keys/values
        for i, blk in enumerate(self.blocks):    # pass through the blocks one after another
            h, kv = blk(h, None if pasts is None else pasts[i])   # each block gets its own layer's cache
            new_pasts.append(kv)                 # remember this layer's keys/values
        auxs = [b.mlp.aux for b in self.blocks if isinstance(b.mlp, MoE)]   # the balancing losses of all MoE layers
        self.aux = sum(auxs) / len(auxs) if auxs else 0.0               # their average (0 for a dense model); added to the loss in run()
        logits = self.head(self.ln_f(h))         # normalise, then 65 scores per position
        loss = None if targets is None else F.cross_entropy(logits.view(-1, vocab_size), targets.view(-1))   # the language-model loss ONLY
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

def lr_at(step):                                 # learning rate: linear warm-up, then cosine decay to 0 (GPT-1, as in Stage F)
    if step < WARMUP:                            # warm-up: start tiny, climb straight up
        return LR * (step + 1) / WARMUP          # 1/100 of LR at step 0 ... LR at step 99
    progress = (step - WARMUP) / max(1, STEPS - WARMUP)   # 0 right after warm-up, 1 at the last step
    return LR * 0.5 * (1 + math.cos(math.pi * progress))  # cosine curve from LR down to 0

@torch.no_grad()                                 # no gradients needed to measure loss
def estimate_loss(model):                        # average language-model loss over many random windows, for train and validation
    model.eval()                                 # evaluation mode (MoE layers then skip the balancing loss)
    out = {}                                     # {"train": loss, "val": loss}
    g = torch.get_rng_state()                    # remember the CPU random state so evaluation does not disturb training
    torch.manual_seed(999)                       # same windows every time we evaluate, so numbers are comparable
    for name, d in (("train", train), ("val", val)):          # both splits
        losses = [model(*get_batch(d, 64))[1].item() for _ in range(100)]   # 100 batches of 64 windows, loss over ALL positions
        out[name] = sum(losses) / len(losses)    # mean loss
    torch.set_rng_state(g)                       # restore the random state
    model.train()                                # back to training mode
    return out                                   # both numbers

@torch.no_grad()                                 # measuring only
def report_load(model, verbose=True):            # how evenly do the experts share the work? (one validation batch, evaluation mode)
    model.eval()                                 # evaluation mode
    torch.manual_seed(5)                         # same batch for every model
    model(get_batch(val, 64)[0])                 # one forward pass fills every MoE layer's .load
    worst, dead = [], 0                          # per-layer "busiest expert / ideal share", and the number of nearly unused experts
    for i, blk in enumerate(model.blocks):       # look at each block
        if isinstance(blk.mlp, MoE):             # only MoE layers have a load
            ld = blk.mlp.load                    # the shares, summing to 1
            ideal = 1.0 / blk.mlp.E              # what a perfectly even split would give each expert
            worst.append((ld.max() / ideal).item())          # 1.0 = perfectly even; 3.0 = busiest expert has 3x its fair share
            dead += int((ld < 0.1 * ideal).sum().item())     # experts getting less than a tenth of their fair share
            if verbose:                          # print the whole row
                print(f"    layer {i} expert load %: " + " ".join(f"{100 * v:4.1f}" for v in ld.tolist()) + f"   (even split = {100 * ideal:.1f})")
    model.train()                                # back to training mode
    return (sum(worst) / len(worst) if worst else float("nan")), dead   # average worst-case ratio, number of dead experts

def run(name, n_layer, **kw):                    # build a model, train it, report; kw goes to GPT(...) (for example moe=dict(...))
    torch.manual_seed(1337)                      # same starting randomness for every experiment (fair comparison)
    model = GPT(n_layer, **kw).to(device)        # build the model, then move all its weights (and buffers) to the GPU
    n_params = sum(p.numel() for p in model.parameters())   # all parameters (every expert counts)
    n_active = model.n_active()                  # parameters used per character
    decay = [p for p in model.parameters() if p.dim() >= 2]       # matrices and tables: get weight decay
    no_decay = [p for p in model.parameters() if p.dim() < 2]     # biases and LayerNorm vectors: no weight decay
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": WEIGHT_DECAY},
                             {"params": no_decay, "weight_decay": 0.0}], lr=LR, betas=(0.9, 0.95))   # Adam with decoupled weight decay
    sync(); t0 = time.time()                     # start the stopwatch (after any pending GPU work)
    print(f"--- {name}: layers={n_layer} params={n_params:,} active_per_token={n_active:,} {kw}", flush=True)
    for step in range(STEPS):                    # the training loop
        for g_ in opt.param_groups:              # set this step's learning rate in both parameter groups
            g_["lr"] = lr_at(step)
        x, y = get_batch(train)                  # a batch of windows (already on the GPU)
        _, loss, _ = model(x, y)                 # forward pass: the language-model loss (model.aux now holds the balancing loss)
        total = loss + model.aux                 # total loss = language-model loss + balancing loss (0 unless balance == "aux")
        if not torch.isfinite(total):            # if training blew up (NaN or infinity), stop and say so
            print(f"    step {step}: loss is {total.item()} -> training diverged", flush=True)
            sync(); return model, dict(name=name, params=n_params, active=n_active, train=float("nan"), val=float("nan"), imb=float("nan"), dead=-1, secs=time.time() - t0)
        opt.zero_grad(set_to_none=True)          # clear old gradients
        total.backward()                         # backpropagation: gradient of the total loss for every weight
        opt.step()                               # AdamW update
        for blk in model.blocks:                 # loss-free balancing: nudge each MoE layer's selection bias using this step's loads
            if isinstance(blk.mlp, MoE):         # (does nothing unless balance == "bias")
                blk.mlp.update_balance()
        if step % EVAL_EVERY == 0 or step == STEPS - 1:        # now and then, measure progress
            e = estimate_loss(model)             # train and validation language-model loss
            print(f"    step {step:5d}  lr {lr_at(step):.5f}  train {e['train']:.4f}  val {e['val']:.4f}", flush=True)
    e = estimate_loss(model)                     # final measurement
    imb, dead = report_load(model)               # expert balance on a validation batch (also prints the table for MoE models)
    sync(); res = dict(name=name, params=n_params, active=n_active, train=e["train"], val=e["val"], imb=imb, dead=dead, secs=time.time() - t0)
    print(f"RESULT {name} params={n_params} active={n_active} train={e['train']:.4f} val={e['val']:.4f} gap={e['val']-e['train']:+.4f} busiest/ideal={imb:.2f} dead_experts={dead} secs={res['secs']:.0f}", flush=True)
    return model, res                            # the trained model and its numbers

# %% ---------------- CELL 3: the experiment list and the runner
# Every MoE experiment keeps the ACTIVE compute per character about equal to the dense MLP (256 hidden numbers), so the comparison is fair:
#   routed: 8 experts x 128 hidden, 2 chosen per character = 256 active.   shared: 1 shared (128) + 16 experts x 32 hidden, 4 chosen = 128 + 128 = 256.
EXPERIMENTS = {                                  # name -> settings passed to run()
    "dense": dict(n_layer=4),                    # the Stage F main model (should reproduce val 1.7371 on the GPU, as in Stage F)
    "moe_noaux": dict(n_layer=4, moe=dict(n_experts=8, k=2, hidden=128, router="softmax", balance="none")),   # plain top-2 routing, nothing keeps it balanced
    "moe_aux": dict(n_layer=4, moe=dict(n_experts=8, k=2, hidden=128, router="softmax", balance="aux", alpha=0.01)),   # + Switch-style balancing loss
    "moe_bias": dict(n_layer=4, moe=dict(n_experts=8, k=2, hidden=128, router="sigmoid", balance="bias", gamma=0.01)),   # DeepSeek-V3: sigmoid + loss-free bias
    "moe_shared": dict(n_layer=4, moe=dict(n_experts=16, k=4, hidden=32, n_shared=1, shared_hidden=128, router="sigmoid", balance="bias", gamma=0.01)),   # DeepSeekMoE: shared + fine-grained experts
}

def run_experiments(names):                      # train the experiments in the list `names`, print a summary table
    results, models = [], {}                     # collected numbers; the trained models by name (for cells 5 and 6)
    for name in names:                           # run each wanted experiment
        model, res = run(name, **EXPERIMENTS[name])   # train it
        results.append(res)                      # keep the numbers
        models[name] = model                     # keep the model
    print("\nSUMMARY (language-model loss over all 64 positions; lower is better)")   # the table
    print(f"{'name':11s} {'params':>9s} {'active':>9s} {'train':>7s} {'val':>7s} {'busiest/ideal':>14s} {'dead':>5s} {'secs':>5s}")   # header
    for r in results:                            # one line per experiment
        print(f"{r['name']:11s} {r['params']:9,d} {r['active']:9,d} {r['train']:7.4f} {r['val']:7.4f} {r['imb']:14.2f} {r['dead']:5d} {r['secs']:5.0f}")
    return results, models                       # the numbers and the models

# %% ---------------- CELL 4: train. Edit the list to choose experiments (names are the keys of EXPERIMENTS above)
# STEPS = 50                                     # un-comment for a quick smoke test (then put it back to 2500 for real results)
results, models = run_experiments(["dense", "moe_noaux", "moe_aux", "moe_bias", "moe_shared"])   # all five; use a shorter list to save time

# %% ---------------- CELL 5: the KV-cache check on an MoE model (needs that model to have been trained in cell 4)
m = models["moe_bias"].eval()                    # the DeepSeek-V3-style model
prompt = torch.tensor([encode("ROMEO:\n")], device=device)       # a prompt in the style of the data, on the GPU
n_new = BLOCK - prompt.shape[1]                  # generate until the context is full
slow = m.generate(prompt, n_new, cached=False)   # greedy, everything recomputed each step
fast = m.generate(prompt, n_new, cached=True)    # greedy, with the KV cache
print("KV cache gives the identical text with MoE layers:", slow.tolist() == fast.tolist())   # expected True (a False would mean a routing tie flipped by rounding)
torch.manual_seed(7)                             # repeatable sampling
print(decode(m.generate(prompt, 300, cached=False, greedy=False)[0].tolist()))   # 300 random-sampled characters from the MoE model

# %% ---------------- CELL 6: what do the experts specialise in? (first MoE layer of a trained model)
@torch.no_grad()                                 # measuring only
def show_experts(model, layer=0, top=6):         # for each expert: which input characters is it given most?
    model.eval()                                 # evaluation mode
    x, _ = get_batch(val, 64)                    # a validation batch of character numbers (64, 64)
    moe = model.blocks[layer].mlp                # the MoE layer we want to look at
    seen = {}                                    # will hold the routing decisions
    def grab(mod, inp, out):                     # a "hook": called automatically after the MoE layer runs
        flat = inp[0].reshape(-1, inp[0].shape[-1])            # the layer's input, one row per token
        pick = mod.router(flat)                  # recompute the router scores for this input
        pick = (pick.softmax(-1) if mod.router_type == "softmax" else pick.sigmoid()) + (mod.bias if mod.balance == "bias" else 0)   # same ranking rule as forward()
        seen["idx"] = pick.topk(mod.k, dim=-1).indices         # which experts each token was sent to
    h = moe.register_forward_hook(grab)          # attach the hook
    model(x)                                     # run the batch (this triggers the hook on the layer we attached it to)
    h.remove()                                   # detach the hook
    ids = x.reshape(-1)                          # the character at every token position
    idx = seen["idx"]                            # (N, k) experts per token
    for e in range(moe.E):                       # one line per expert
        tokens = (idx == e).any(-1)              # which tokens went to expert e
        if tokens.sum() == 0:                    # nobody: dead expert
            print(f"expert {e:2d}: unused"); continue
        chars = torch.bincount(ids[tokens], minlength=vocab_size).float()   # how often each character was sent to this expert
        share = (chars / chars.sum()).topk(top)  # the characters that make up most of its traffic
        print(f"expert {e:2d} ({int(tokens.sum()):5d} tokens): " + "  ".join(f"{repr(itos[i.item()])} {100 * v.item():4.1f}%" for v, i in zip(share.values, share.indices)))
show_experts(models["moe_bias"], layer=0)        # look at the first block of the DeepSeek-V3-style model
