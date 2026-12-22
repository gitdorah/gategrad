# gategrad

Small neural networks that learn all seven basic logic gates, trained with a scalar autograd engine in pure Python. No NumPy, no PyTorch.

The engine and network classes closely follow Andrej Karpathy's [micrograd](https://github.com/karpathy/micrograd). I made this project to understand backpropagation by working through it one scalar at a time.

## What it does

NOT, AND, OR, NAND, NOR, XOR and XNOR each get their own network with its own weights. Each network is trained on its gate's truth table, then checked against it.

## Run it

You only need Python 3.

```bash
git clone https://github.com/gitdorah/gategrad.git
cd gategrad
python3 gategrad.py
```

The script prints the loss during training, then each network's output for every input.

## How it works

1. **Forward pass:** the network computes an output for every row of the truth table. Each operation is recorded in a graph of `Value` objects.
2. **Loss:** the squared errors are summed over all rows.
3. **Backward pass:** `backward()` walks the graph in reverse topological order and uses the chain rule to find the gradient of every weight and bias.
4. **Update:** gradient descent moves each parameter a small step against its gradient.

Each network has one hidden layer of 8 ReLU neurons and a single linear output.

## Why XOR and XNOR are harder

| A | B | AND | XOR |
|---|---|-----|-----|
| 0 | 0 | 0 | 0 |
| 0 | 1 | 0 | 1 |
| 1 | 0 | 0 | 1 |
| 1 | 1 | 1 | 0 |

Plot the inputs as points on a square. For AND, one straight line separates the 1s from the 0s. For XOR, the 1s sit on opposite corners, so no single line works. XNOR has the same problem.

A model without a hidden layer can only draw one line. The hidden ReLU layer lets the network bend that boundary, which is what makes XOR and XNOR learnable.

## Files

| File | Purpose |
|------|---------|
| `engine.py` | `Value` class with automatic differentiation |
| `nn.py` | `Neuron`, `Layer` and `MLP` classes |
| `training.py` | Gradient descent training loop |
| `gategrad.py` | Trains and tests all seven gates |

## Limitations

- It works on one scalar at a time, so it is slow and meant for learning.
- Training depends on the random starting weights. With an unlucky seed, ReLU neurons can get stuck at zero and a gate may not converge. The seed is set in `nn.py`.

## Credits

Based on [micrograd](https://github.com/karpathy/micrograd) by Andrej Karpathy, released under the MIT licence.