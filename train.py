import os
import numpy as np

from data import tokenize, build_vocab, get_training_pairs, get_negative_samples
from model import Word2Vec

EMBED_DIM = 50
WINDOW_SIZE = 2
NEG_SAMPLES = 5
LEARNING_RATE = 0.025
EPOCHS = 15
MIN_COUNT = 1


def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8)


def most_similar(word, model, word2idx, idx2word, top_k=5):
    if word not in word2idx:
        return []
    query = model.get_embedding(word2idx[word])
    similarities = []
    for i in range(model.vocab_size):
        if i != word2idx[word]:
            sim = cosine_similarity(query, model.get_embedding(i))
            similarities.append((idx2word[i], sim))
    similarities.sort(key=lambda x: x[1], reverse=True)
    return similarities[:top_k]

def train():
    corpus_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "corpus.txt")
    with open(corpus_path, "r", encoding="utf-8") as f:
        text = f.read()

    tokens = tokenize(text)
    word2idx, idx2word, counts = build_vocab(tokens, min_count=MIN_COUNT)
    vocab_size = len(word2idx)

    print(f"Tokens: {len(tokens)}, Vocabulary: {vocab_size}")
    print(f"Embed dim: {EMBED_DIM}, Window: {WINDOW_SIZE}, Negatives: {NEG_SAMPLES}")
    print(f"Epochs: {EPOCHS}, Learning rate: {LEARNING_RATE}")
    print("-" * 50)

    model = Word2Vec(vocab_size, embed_dim=EMBED_DIM)

    for epoch in range(1, EPOCHS + 1):
        pairs = get_training_pairs(tokens, word2idx, window_size=WINDOW_SIZE)
        np.random.shuffle(pairs)

        epoch_loss = 0.0

        for center_idx, context_idx in pairs:
            neg_indices = get_negative_samples(context_idx, vocab_size, counts, word2idx, k=NEG_SAMPLES)

            loss = model.forward(center_idx, context_idx, neg_indices)
            epoch_loss += loss

            grad_vc, grad_vo, grad_vn = model.backward(center_idx, context_idx, neg_indices)

            model.W_in[center_idx] -= LEARNING_RATE * grad_vc
            model.W_out[context_idx] -= LEARNING_RATE * grad_vo
            model.W_out[neg_indices] -= LEARNING_RATE * grad_vn

        avg_loss = epoch_loss / len(pairs)
        print(f"Epoch {epoch}/{EPOCHS} - loss: {avg_loss:.4f}")

    print("\n" + "=" * 50)
    print("Most similar words:")
    print("=" * 50)

    test_words = ["messi", "ronaldo", "goalkeeper", "barcelona","champion", "defender", "ball", "coach"]

    for word in test_words:
        if word not in word2idx:
            continue
        results = most_similar(word, model, word2idx, idx2word, top_k=4)
        print(f"  {word} -> " + ", ".join(f"{w} ({s:.3f})" for w, s in results))


if __name__ == "__main__":
    train()
