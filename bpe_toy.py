# bpe_toy.py: a tiny byte-pair-encoding trainer (the tokenizer idea behind GPT-1 and GPT-2) on Tiny Shakespeare.
# Run with:  uv run bpe_toy.py     (needs input.txt in the same folder)
from collections import Counter                      # Counter: counts how often each item appears

text = open("input.txt", encoding="utf-8").read()[:200000]   # first 200,000 characters of the text (enough to see the idea)
ids = list(text.encode("utf-8"))                     # turn the text into raw bytes: numbers 0..255 (GPT-2 also starts from bytes)
vocab = {i: bytes([i]) for i in range(256)}          # table: token number -> the bytes it stands for; starts with the 256 single bytes
start = len(ids)                                     # remember the starting length to measure compression later

def merge(seq, pair, new_id):                        # replace every adjacent occurrence of `pair` by the single token `new_id`
    out, i = [], 0                                   # the new sequence, and a reading position
    while i < len(seq):                              # walk through the sequence
        if i < len(seq) - 1 and (seq[i], seq[i+1]) == pair:   # do the next two tokens form the pair?
            out.append(new_id); i += 2               # yes: write the new token and skip both old ones
        else:                                        # no:
            out.append(seq[i]); i += 1               # copy the token unchanged
    return out                                       # the shorter sequence

for step in range(60):                               # learn 60 merges
    pair = Counter(zip(ids, ids[1:])).most_common(1)[0][0]   # count all adjacent pairs, take the most frequent one
    new_id = 256 + step                              # give the new token the next free number
    ids = merge(ids, pair, new_id)                   # rewrite the whole text with the new token
    vocab[new_id] = vocab[pair[0]] + vocab[pair[1]]  # the new token stands for the two old ones glued together
    if step < 12 or step in (29, 59):                # print the first 12 merges and two later ones
        print(f"merge {step+1:2d}: {vocab[pair[0]]!r} + {vocab[pair[1]]!r} -> {vocab[new_id]!r}")

print(f"\nsequence length: {start} bytes -> {len(ids)} tokens with a vocabulary of {256+60} ({start/len(ids):.2f} bytes per token)")   # compression
