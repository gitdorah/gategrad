
def train(gate, xs, ys, iterations, learning_rate):
    for k in range(iterations):

        # forward pass
        ypred = [gate(x) for x in xs]
        loss = sum((yout - ygt)**2 for ygt, yout in zip(ys, ypred))

        #backward pass
        gate.zero_grad()
        loss.backward() 

        #update
        for p in gate.parameters():
            p.data += -learning_rate * p.grad

        if k % 100 == 0:
            print(k, ": loss: ", loss.data)