import nn, training

xy = [1, 0]
nand_gate = nn.MLP(2, [3, 1])

## print(nand_gate(xy))

xs = [
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
]

ys = [1, 1, 1, 0]

print("Training the model: ")
training.train(nand_gate, xs, ys, 1500, 0.01)
print()

not_gate = lambda x : nand_gate([x, x])
and_gate = lambda xy : not_gate(nand_gate(xy))
or_gate = lambda xy : nand_gate([not_gate(xy[0]), not_gate(xy[1])])
nor_gate = lambda xy : not_gate(or_gate(xy))
xor_gate = lambda xy : nand_gate([nand_gate([xy[0] , nand_gate(xy)]), nand_gate([nand_gate(xy), xy[1]])])
xnor_gate = lambda xy : not_gate(xor_gate(xy))

print("not")
print("1 --> ", not_gate(1).data)
print("0 --> ", not_gate(0).data)

print("nand")
for xy in xs:
    print(xy, "-->", nand_gate(xy).data)
    
print("and")
for xy in xs:
    print(xy, "-->", and_gate(xy).data)

print("or")
for xy in xs:
     print(xy, "-->", or_gate(xy).data)

print("nor")
for xy in xs:
    print(xy, "-->", nor_gate(xy).data)

print("xor")
for xy in xs:
    print(xy, "-->", xor_gate(xy).data)

print("xnor")
for xy in xs:
    print(xy, "-->", xnor_gate(xy).data)
