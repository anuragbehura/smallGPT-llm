with open("input.txt", encoding="utf-8") as f:
    text = f.read()

print(len(text))
print(text[:100])

chars = sorted(set(text))
vocab_size = len(chars)
print(vocab_size)
print(repr("".join(chars)))

stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for ch, i in stoi.items()}

def encode(s): return [stoi[c] for c in s]
def decode(ids): return "".join(itos[i] for i in ids)

print(encode("hii there"))
print(decode(encode("hii there")))

ids = encode(text)          # the whole book as numbers
print(len(ids), ids[:10])

# N[a][b] = how many times character b follows character a
N = [[0] * vocab_size for _ in range(vocab_size)]
for a, b in zip(ids, ids[1:]):
    N[a][b] += 1

print(N[stoi["q"]][stoi["u"]])   # 'u' after 'q'
print(N[stoi["q"]][stoi["x"]])   # 'x' after 'q'

pairs = [(N[a][b], itos[a], itos[b])
         for a in range(vocab_size)
         for b in range(vocab_size)]
pairs.sort(reverse=True)
for count, a, b in pairs[:5]:
    print(repr(a), repr(b), count)

P = []
for row in N:
    total = sum(row) + vocab_size      # +1 for every character
    P.append([(c + 1) / total for c in row])

row = P[stoi["q"]]
print(round(sum(row), 6))              # must be 1.0
print(round(row[stoi["u"]], 3))        # P(next='u' | current='q')

import random
random.seed(42)

def generate(n, start="\n"):
    ix = stoi[start]
    out = [start]
    for _ in range(n):
        ix = random.choices(range(vocab_size), weights=P[ix])[0]
        out.append(itos[ix])
    return "".join(out)

print(generate(300))

import math

nll = 0.0
for a, b in zip(ids, ids[1:]):
    nll += -math.log(P[a][b])
loss = nll / (len(ids) - 1)
print(round(loss, 4))                  # our model
print(round(math.log(vocab_size), 4))  # pure random guessing
