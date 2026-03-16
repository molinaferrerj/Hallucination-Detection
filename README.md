# Word2Vec Skip-gram with Negative Sampling

A Word2Vec implementation from scratch using only NumPy. The model learns word embeddings by training on a football corpus and uses negative sampling to make training efficient.

## How to run
pip install numpy
python train.py


## Files
"corpus.txt" — training text (football articles)
"data.py" — tokenization, vocabulary, training pair generation
"model.py" — Word2Vec model (forward pass, gradients, parameter updates)
"train.py" — training loop and evaluation


## How it works 
The skip-gram model predicts context words given a center word. Instead of using a full softmax (which would be too slow), it uses negative sampling — for each real (center, context) pair, we sample a few random "negative" words and train the model to distinguish real pairs from fake ones. After training, words that appear in similar contexts end up with similar embeddings.