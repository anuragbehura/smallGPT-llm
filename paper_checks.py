# paper_checks.py: checks numbers from "Attention Is All You Need", GPT-1 and GPT-2 with plain Python + numpy.
# Run with:  uv run --with numpy paper_checks.py
import numpy as np                                   # numpy: arrays and math (used for the position encoding test)
import math                                          # math: sin, cos for the rotation matrix

# ---------- Check 1: do the papers' hyperparameters give the parameter counts the papers state? ----------
def gpt_params(layers, d, vocab, ctx):               # count learnable numbers in a GPT-style decoder
    attn = 4*d*d + 4*d                               # attention: q,k,v and output matrices (4 matrices d x d) plus 4 bias vectors
    mlp = 2*d*(4*d) + 4*d + d                        # MLP: d->4d and 4d->d matrices plus their biases
    norms = 2 * 2*d                                  # two layer norms per block, each with gamma and beta (2d numbers)
    block = attn + mlp + norms                       # everything inside one transformer block
    return layers*block + vocab*d + ctx*d + 2*d      # all blocks + token table + position table + final layer norm (output layer is tied to the token table)

print("GPT-style counts (output layer shares the token embedding):")   # header
models = {                                           # name: (layers, d_model, vocab size, context length, number printed in the paper)
    "GPT-1 (vocab 40,478 assumed, ctx 512)": (12, 768, 40478, 512, 117),
    "GPT-2 small":  (12, 768, 50257, 1024, 117),     # GPT-2 paper Table 2 says 117M
    "GPT-2 medium": (24, 1024, 50257, 1024, 345),    # says 345M
    "GPT-2 large":  (36, 1280, 50257, 1024, 762),    # says 762M
    "GPT-2 XL":     (48, 1600, 50257, 1024, 1542),   # says 1542M
}
for name, (L, d, V, C, paper) in models.items():     # go through each model
    print(f"  {name:38s} computed {gpt_params(L, d, V, C)/1e6:7.1f}M   paper table: {paper}M")   # compare our count to the paper's

d, ff, V = 512, 2048, 37000                          # Transformer base: model width, feed-forward width, shared vocabulary
def tr_params(d, ff, V):                             # parameters of the encoder-decoder Transformer with N = 6 layers each
    attn = 4*d*d + 4*d                               # one attention sub-layer
    ffn = 2*d*ff + ff + d                            # one feed-forward sub-layer
    ln = 2*d                                         # one layer norm
    enc = 6 * (attn + ffn + 2*ln)                    # encoder layer: self-attention + feed-forward, 2 norms
    dec = 6 * (2*attn + ffn + 3*ln)                  # decoder layer: self-attention + cross-attention + feed-forward, 3 norms
    return enc + dec + V*d                           # plus ONE shared embedding table (the paper shares it with the output layer)
print(f"Transformer base: {tr_params(512, 2048, V)/1e6:.1f}M (paper: 65M)")   # base model
print(f"Transformer big : {tr_params(1024, 4096, V)/1e6:.1f}M (paper: 213M)") # big model

# ---------- Check 2: the learning-rate formula, eq. (3) of the Transformer paper ----------
def lrate(step, d=512, warm=4000):                   # lrate = d^-0.5 * min(step^-0.5, step * warm^-1.5)
    return d**-0.5 * min(step**-0.5, step * warm**-1.5)   # first term decays, second grows: the smaller one wins, so it rises then falls
print("\nlearning rate: step 1 %.2e | step 2000 %.2e | step 4000 (peak) %.2e | step 100000 %.2e" % (
      lrate(1), lrate(2000), lrate(4000), lrate(100000)))   # warm-up from tiny, peak at step 4000, slow decay

# ---------- Check 3: sinusoidal position encoding, and the paper's claim that PE(pos+k) is a linear function of PE(pos) ----------
def pe(pos, d=16):                                   # position encoding vector for one position
    i = np.arange(d // 2)                            # index of each sin/cos pair
    w = 1 / 10000**(2*i/d)                           # frequency of each pair: from fast (1) to slow (1/10000)
    out = np.zeros(d)                                # the vector, d numbers
    out[0::2] = np.sin(pos * w)                      # even slots hold sin(pos * frequency)
    out[1::2] = np.cos(pos * w)                      # odd slots hold cos(pos * frequency)
    return out                                       # same size as the token embedding, so the two can be added

d, k = 16, 5                                         # vector size, and the shift we test
w = 1 / 10000**(2*np.arange(d // 2)/d)               # the same frequencies
M = np.zeros((d, d))                                 # the matrix that should move any position forward by k
for j in range(d // 2):                              # each sin/cos pair is rotated by the angle k * frequency
    c, s = math.cos(k*w[j]), math.sin(k*w[j])        # cos and sin of that angle
    M[2*j, 2*j], M[2*j, 2*j+1] = c, s                # 2x2 rotation block, top row
    M[2*j+1, 2*j], M[2*j+1, 2*j+1] = -s, c           # 2x2 rotation block, bottom row
err = max(np.abs(M @ pe(p) - pe(p + k)).max() for p in range(0, 1000, 37))   # largest mistake over 28 positions
print("\nPE(pos+5) == M5 @ PE(pos) for 28 different positions; max error %.2e" % err)   # about 1e-14 means: true
print("dot(PE(50), PE(50+k)) by distance k:", [round(float(pe(50) @ pe(50 + k)), 2) for k in (0, 1, 2, 5, 10, 20, 50, 100)])   # similarity vs distance
print("PE norm^2 (always d/2 = %d):" % (d // 2), round(float(pe(7) @ pe(7)), 3))   # every position vector has the same length

# ---------- Check 4: attention costs n^2*d, recurrence costs n*d^2 (paper Table 1): which is cheaper? ----------
for n in (64, 512, 4096):                            # sequence lengths
    attn_cost, rnn_cost = n*n*512, n*512*512         # per-layer cost with d = 512
    print(f"n={n:5d} d=512: self-attn n^2*d = {attn_cost:>13,}   recurrent n*d^2 = {rnn_cost:>13,}   attn cheaper: {attn_cost < rnn_cost}")   # attention wins only when n < d
