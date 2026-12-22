import nn, training

two_inputs = [[0, 0], [0, 1], [1, 0], [1, 1]]

# name: (inputs, expected outputs)
gates = {
    "not":  ([[0], [1]], [1, 0]),
    "and":  (two_inputs, [0, 0, 0, 1]),
    "or":   (two_inputs, [0, 1, 1, 1]),
    "nand": (two_inputs, [1, 1, 1, 0]),
    "nor":  (two_inputs, [1, 0, 0, 0]),
    "xor":  (two_inputs, [0, 1, 1, 0]),
    "xnor": (two_inputs, [1, 0, 0, 1]),
}

trained = {}

# every gate gets its own network, with its own weights
for name, (xs, ys) in gates.items():
    print("Training", name)
    model = nn.MLP(len(xs[0]), [8, 1])
    training.train(model, xs, ys, 1500, 0.05)
    trained[name] = model
    print()

for name, (xs, ys) in gates.items():
    print(name)
    for x, y in zip(xs, ys):
        out = trained[name](x).data
        result = 1 if out > 0.5 else 0
        status = "correct" if result == y else "WRONG"
        print(x, "-->", result, f"(raw {out:.3f})", status)
    print()