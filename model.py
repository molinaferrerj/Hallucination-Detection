import numpy as np

def sigmoid(x):
    x = np.clip(x, -500, 500)
    return 1.0 / (1.0 + np.exp(-x))


class Word2Vec:
    def __init__(self, vocab_size, embed_dim=50):
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.W_in = np.random.uniform(-0.5 / embed_dim, 0.5 / embed_dim,
        (vocab_size, embed_dim))
        self.W_out = np.zeros((vocab_size, embed_dim))

    def forward(self, center_idx, context_idx, neg_indices):
        v_c = self.W_in[center_idx]
        v_o = self.W_out[context_idx]
        v_neg = self.W_out[neg_indices]

        pos_score = np.dot(v_c, v_o)
        neg_scores = v_neg @ v_c

        loss = -np.log(sigmoid(pos_score) + 1e-8) - np.sum(np.log(sigmoid(-neg_scores) + 1e-8))
        return float(loss)

    def backward(self, center_idx, context_idx, neg_indices):
        v_c = self.W_in[center_idx]
        v_o = self.W_out[context_idx]
        v_neg = self.W_out[neg_indices]

        pos_error = sigmoid(np.dot(v_c, v_o)) - 1.0
        grad_v_o = pos_error * v_c
        grad_v_c = pos_error * v_o

        neg_scores = v_neg @ v_c
        neg_errors = sigmoid(neg_scores)
        grad_v_neg = neg_errors[:, None] * v_c[None, :]
        grad_v_c += neg_errors @ v_neg

        return grad_v_c, grad_v_o, grad_v_neg

    def get_embedding(self, word_idx):
        return self.W_in[word_idx]
