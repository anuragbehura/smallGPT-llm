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

block_size = 8     # how many previous characters the model sees

def make_xy(d):
    w = d.unfold(0, block_size + 1, 1)   # sliding windows
    return w[:, :-1], w[:, -1]           # inputs, target

x, y = make_xy(train)
xv, yv = make_xy(val)
print(x.shape, y.shape)
for i in range(3):
    print(repr(decode(x[i].tolist())), "->",
          repr(decode([y[i].item()])))

torch.manual_seed(42)
emb_dim, hidden = 10, 200

C  = torch.randn(vocab_size, emb_dim)
W1 = torch.randn(block_size * emb_dim, hidden) * 0.2
b1 = torch.zeros(hidden)
W2 = torch.randn(hidden, vocab_size) * 0.01
b2 = torch.zeros(vocab_size)
params = [C, W1, b1, W2, b2]
for p in params:
    p.requires_grad = True
print(sum(p.numel() for p in params))

def forward(xs):
    e = C[xs]                       # (B, block, emb_dim)
    e = e.reshape(e.shape[0], -1)   # flatten to (B, block*emb)
    h = torch.tanh(e @ W1 + b1)     # hidden layer
    return h @ W2 + b2              # logits (B, 65)

print(forward(x[:4]).shape)
l0 = F.cross_entropy(forward(x[:5000]), y[:5000])
print(round(l0.item(), 4))

opt = torch.optim.Adam(params, lr=0.01)
for step in range(1, 20001):
    idx = torch.randint(0, len(x), (128,))
    loss = F.cross_entropy(forward(x[idx]), y[idx])
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step == 15000:               # lower the learning rate
        for g in opt.param_groups:
            g["lr"] = 0.001
    if step == 1 or step % 2500 == 0:
        print(step, round(loss.item(), 4))

@torch.no_grad()
def evaluate(xs, ys):
    return F.cross_entropy(forward(xs), ys).item()

ti = torch.randint(0, len(x), (100000,))
print("train", round(evaluate(x[ti], y[ti]), 4))
print("val  ", round(evaluate(xv, yv), 4))

@torch.no_grad()
def generate(n):
    ctx = [stoi["\n"]] * block_size    # start: all newlines
    out = []
    for _ in range(n):
        logits = forward(torch.tensor([ctx]))
        p = torch.softmax(logits, dim=1)
        ix = torch.multinomial(p, 1).item()
        ctx = ctx[1:] + [ix]            # slide the window
        out.append(itos[ix])
    return "".join(out)

torch.manual_seed(42)
print(generate(400))
