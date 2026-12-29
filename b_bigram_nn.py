import torch
import torch.nn.functional as F

# same data + tokenizer as Stage A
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
print(data.shape, train.shape, val.shape)

# input = a character, target = the character after it
x, y = train[:-1], train[1:]
print(x[:5], y[:5])
print(decode(x[:5].tolist()), "->", decode(y[:5].tolist()))

torch.manual_seed(42)
W = torch.randn(vocab_size, vocab_size, requires_grad=True)

xb = x[:4]                          # 4 example inputs
onehot = F.one_hot(xb, vocab_size).float()
print(onehot.shape)                 # 4 rows, 65 columns
logits = onehot @ W                 # 4 x 65 scores
print(torch.equal(logits, W[xb]))   # same as a row lookup
probs = torch.softmax(logits, dim=1)
print(probs.sum(dim=1).detach())    # each row sums to 1

def loss_fn(xs, ys):
    logits = W[xs]                       # row lookup
    return F.cross_entropy(logits, ys)   # softmax + -log(p)

print(round(loss_fn(x[:10000], y[:10000]).item(), 4))
print(round(torch.log(torch.tensor(65.0)).item(), 4))

opt = torch.optim.Adam([W], lr=0.05)
for step in range(1, 1501):
    idx = torch.randint(0, len(x), (4096,))  # random mini-batch
    loss = loss_fn(x[idx], y[idx])
    opt.zero_grad()
    loss.backward()                          # gradients
    opt.step()                               # update W
    if step == 1 or step % 250 == 0:
        print(step, round(loss.item(), 4))

xv, yv = val[:-1], val[1:]
with torch.no_grad():
    print("train", round(loss_fn(x, y).item(), 4))
    print("val  ", round(loss_fn(xv, yv).item(), 4))

# Stage A counting model, built from TRAIN data only
N = torch.bincount(x * vocab_size + y,
                   minlength=vocab_size**2)
N = N.reshape(vocab_size, vocab_size).float()
P = (N + 1) / (N + 1).sum(dim=1, keepdim=True)
cnt_val = -P[xv, yv].log().mean()
print("counting val", round(cnt_val.item(), 4))

# do the two models agree? P('u' after 'q')
q, u = stoi["q"], stoi["u"]
print(round(P[q, u].item(), 3))
print(round(torch.softmax(W[q], dim=0)[u].item(), 3))

@torch.no_grad()
def generate(n, start="\n"):
    ix = stoi[start]
    out = [start]
    for _ in range(n):
        p = torch.softmax(W[ix], dim=0)
        ix = torch.multinomial(p, 1).item()
        out.append(itos[ix])
    return "".join(out)

torch.manual_seed(42)
print(generate(300))
