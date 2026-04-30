# LoRA, Self-Attention, and Neural Network Fundamentals

This project is a learning notebook for building intuition around core deep learning mechanics in PyTorch. It starts from the smallest possible trainable model, a single linear neuron, then moves into the mathematical ideas used in transformer-style models: scaled dot-product self-attention, causal masking, and Low-Rank Adaptation (LoRA).

The goal of the notebook is not to train a large model. The goal is to understand the logic behind the operations that large models use: how parameters learn, how attention scores are computed, why masking controls information flow, and how LoRA fine-tunes a model efficiently by training only a small number of additional parameters.

## Notebook

Main file:

- `Untitled.ipynb`

The notebook is written in Python using PyTorch. It is organized as a sequence of small experiments, where each section isolates one mathematical idea and implements it directly.

## Concepts Covered

### 1. Manual Linear Regression

The first section generates synthetic data from a noisy linear rule:

```text
y = 3x + 2 + noise
```

The model tries to recover the underlying weight and bias using:

```text
y_hat = wx + b
```

Here:

- `w` is the learnable weight.
- `b` is the learnable bias.
- `x` is the input.
- `y_hat` is the model prediction.
- `y` is the target value.

The loss is mean squared error:

```text
MSE = (1 / n) * sum((y_hat_i - y_i)^2)
```

This measures how far the model predictions are from the target values. During training, PyTorch computes gradients with `loss.backward()`, and stochastic gradient descent updates the parameters:

```text
theta = theta - learning_rate * gradient
```

In this notebook, the manually created parameters `w` and `b` are optimized directly. The printed loss decreases over time, showing that the model is learning a line close to the original relationship.

### 2. Single Neuron With `nn.Module`

The next section wraps the same idea inside a PyTorch module:

```python
class SingleNeuron(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(1, 1)

    def forward(self, x):
        return self.linear(x)
```

Mathematically, `nn.Linear(1, 1)` still represents:

```text
y_hat = wx + b
```

The difference is structural. Instead of managing `w` and `b` manually, PyTorch stores them inside the module as trainable parameters. This is the standard pattern used in larger neural networks:

1. Define layers in `__init__`.
2. Define computation in `forward`.
3. Compute loss.
4. Backpropagate gradients.
5. Update parameters with an optimizer.

The trained parameter values move close to the true data-generating rule, where the ideal weight is `3` and the ideal bias is `2`.

### 3. Scaled Dot-Product Self-Attention

The notebook then implements self-attention from scratch.

Self-attention uses three matrices:

- `Q`, the query matrix.
- `K`, the key matrix.
- `V`, the value matrix.

Each token has a query, key, and value vector. Attention compares queries against keys to decide how much each token should attend to every other token.

The attention score matrix is:

```text
scores = QK^T
```

If `Q` has shape `(seq_len, d_k)` and `K` has shape `(seq_len, d_k)`, then:

```text
QK^T -> (seq_len, seq_len)
```

Each row represents one token asking: "How much should I pay attention to every token in the sequence?"

The scores are scaled by the square root of the key dimension:

```text
scaled_scores = QK^T / sqrt(d_k)
```

This scaling prevents dot products from becoming too large when the vector dimension increases. Large dot products can push softmax into very sharp distributions, which can make gradients less stable.

Softmax converts the scores into probabilities:

```text
attention_weights = softmax(QK^T / sqrt(d_k))
```

The final attention output is a weighted mixture of the value vectors:

```text
Attention(Q, K, V) = softmax(QK^T / sqrt(d_k))V
```

The notebook verifies that each row of the attention matrix sums to `1`, which confirms that each token distributes its attention probability across the sequence.

### 4. Causal Masking

The masking section modifies attention so tokens cannot look into the future. This is required for autoregressive language modeling, where a model predicts the next token using only previous tokens.

The causal mask is an upper triangular matrix filled with `-inf` above the diagonal:

```text
[
  [0,   -inf, -inf, -inf],
  [0,    0,   -inf, -inf],
  [0,    0,    0,   -inf],
  [0,    0,    0,    0  ]
]
```

This mask is added to the attention scores before softmax:

```text
masked_scores = scores + mask
```

Because:

```text
softmax(-inf) = 0
```

all future positions receive zero attention probability. The printed attention matrix shows this clearly: all values above the diagonal are `0`, meaning token `i` can only attend to tokens `0` through `i`.

### 5. Low-Rank Adaptation (LoRA)

The final section implements a minimal LoRA layer.

LoRA is a parameter-efficient fine-tuning method. Instead of updating the full original weight matrix of a model, LoRA freezes the original weight matrix and learns a low-rank update.

A normal linear layer uses:

```text
output = xW^T
```

LoRA changes this to:

```text
output = xW^T + (alpha / r) * xA^T B^T
```

Where:

- `W` is the original frozen weight matrix.
- `A` and `B` are small trainable low-rank matrices.
- `r` is the rank of the LoRA update.
- `alpha` is a scaling factor.

In the notebook:

```text
W shape: (d, d)
A shape: (r, d)
B shape: (d, r)
```

The low-rank update is:

```text
Delta W = BA
```

Instead of learning all `d * d` values in `W`, LoRA learns only:

```text
r * d + d * r = 2dr
```

For the notebook values:

```text
d = 64
r = 8
```

A full trainable matrix would require:

```text
64 * 64 = 4096 trainable parameters
```

The LoRA update requires:

```text
2 * 64 * 8 = 1024 trainable parameters
```

So the notebook demonstrates how LoRA can adapt a model while training far fewer parameters. The printed parameter list confirms the intended behavior:

- `W` has `requires_grad = False`, so it is frozen.
- `A` has `requires_grad = True`, so it is trainable.
- `B` has `requires_grad = True`, so it is trainable.

## Cell-by-Cell Logic

| Section | What It Does | Mathematical Idea |
| --- | --- | --- |
| Imports | Loads PyTorch, neural network tools, math utilities, and NumPy | Prepares tensor operations and neural network primitives |
| Synthetic data | Creates noisy linear data | Models a known function: `y = 3x + 2 + noise` |
| Manual training | Optimizes `w` and `b` directly | Gradient descent on mean squared error |
| Parameter print | Shows learned `w` and `b` | Confirms parameters move toward the true slope and intercept |
| `SingleNeuron` | Rebuilds the same model with `nn.Module` | Shows how PyTorch layers store trainable parameters |
| Self-attention | Computes `softmax(QK^T / sqrt(d_k))V` | Core attention operation used in transformers |
| Attention check | Sums attention weights across rows | Confirms softmax creates valid probability distributions |
| Causal masking | Blocks attention to future tokens | Enables autoregressive sequence modeling |
| LoRA layer | Freezes `W` and trains `A` and `B` | Demonstrates parameter-efficient fine-tuning |

## Expected Results

When the notebook is run, the main expected observations are:

- The linear regression loss decreases during training.
- The learned weight approaches `3`.
- The learned bias approaches `2`.
- The self-attention output has shape `(seq_len, d_k)`.
- Attention weight rows sum to `1`.
- The causal attention matrix has zeros above the diagonal.
- The LoRA layer returns output with shape `(batch_size, d)`.
- Only the LoRA matrices `A` and `B` are trainable.

These results show that each implementation is doing what the math predicts.

## Requirements

The notebook uses:

- Python 3
- PyTorch
- NumPy
- Jupyter Notebook or JupyterLab

Install the basic dependencies with:

```bash
pip install torch numpy jupyter
```

Then run:

```bash
jupyter notebook
```

Open `Untitled.ipynb` and execute the cells in order.

## Why This Project Matters

This notebook builds up from first principles instead of treating neural networks as black boxes. The manual linear regression section explains how parameters learn through gradients. The `nn.Module` section connects that same math to PyTorch's standard model structure. The attention section explains how tokens communicate through query-key similarity. The masking section shows how transformers enforce left-to-right prediction. The LoRA section explains how modern fine-tuning can update large models efficiently without retraining every original parameter.

Together, these experiments demonstrate the mathematical and logical foundation behind several important deep learning ideas:

- Optimization through gradient descent.
- Loss minimization with mean squared error.
- Parameterized models using weights and biases.
- Tensor shape reasoning.
- Query-key-value attention.
- Softmax probability distributions.
- Causal masking for autoregressive models.
- Low-rank matrix factorization for efficient fine-tuning.

The notebook is intentionally small, but each section reflects an idea used in real neural network systems.
