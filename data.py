import re
import numpy as np
from collections import Counter


def tokenize(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    return text.split()


def build_vocab(tokens, min_count=1):
    counts = Counter(tokens)
    vocab = [w for w, freq in counts.most_common() if freq >= min_count]
    word2idx = {w: i for i, w in enumerate(vocab)}
    idx2word = {i: w for i, w in enumerate(vocab)}
    return word2idx, idx2word, counts


def get_negative_samples(context_idx, vocab_size, counts, word2idx, k=5):
    freqs = np.array([counts[w] ** 0.75 for w in word2idx.keys()])
    probs = freqs / freqs.sum()

    negatives = []
    while len(negatives) < k:
        candidate = np.random.choice(vocab_size, p=probs)
        if candidate != context_idx:
            negatives.append(candidate)

    return np.array(negatives)


def get_training_pairs(tokens, word2idx, window_size=2):
    indexed = [word2idx[t] for t in tokens if t in word2idx]

    pairs = []
    for i, center in enumerate(indexed):
        radius = np.random.randint(1, window_size + 1)
        for j in range(max(0, i - radius), min(len(indexed), i + radius + 1)):
            if j != i:
                pairs.append((center, indexed[j]))

    return pairs
