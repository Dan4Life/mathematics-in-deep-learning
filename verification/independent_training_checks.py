"""Numerical checks independent of the course's answer keys."""
from pathlib import Path
import json
import numpy as np
import torch

WORK = Path(__file__).resolve().parent
ROOT = WORK.parent / 'Training a Network'

def definitions(task, indices):
    nb = json.loads((next(ROOT.glob(f'{task}.*')) / 'task.ipynb').read_text(encoding='utf-8'))
    namespace = {'np': np, 'numpy': np}
    for index in indices:
        code = ''.join(nb['cells'][index]['source']).split('with safecatch():')[0]
        exec(compile(code, f'task-{task}-cell-{index}', 'exec'), namespace)
    return namespace

def finite_difference(function, array, epsilon=1e-6):
    result = np.empty_like(array, dtype=float)
    for index in np.ndindex(array.shape):
        plus, minus = array.copy(), array.copy()
        plus[index] += epsilon
        minus[index] -= epsilon
        result[index] = (function(plus) - function(minus)) / (2 * epsilon)
    return result

checks = 0
max_error = 0.0

def compare(actual, expected):
    global checks, max_error
    actual = np.asarray(actual).reshape(np.shape(expected))
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-7)
    checks += 1
    max_error = max(max_error, float(np.max(np.abs(actual - expected))))

manual = definitions(7, [6, 10, 14, 18, 22, 26])
auto = definitions(8, [6, 23, 26])
Node = auto['Node']
rng = np.random.default_rng(20261130)
for _ in range(12):
    x, w = rng.normal(size=2), rng.normal(size=4)
    expected_w = finite_difference(lambda v: manual['graph_value'](x, v)[0], w)
    expected_x = finite_difference(lambda v: manual['graph_value'](v, w)[0], x)
    manual_w = np.array([manual['dy_' + name](x, w)[1] for name in ('db1', 'db2', 'dc1', 'dc2')])
    compare(manual_w, expected_w)
    xn, wn = [Node(v) for v in x], [Node(v) for v in w]
    result = auto['graph_value'](xn, wn)
    result.backward()
    compare([n.grad for n in wn], expected_w)
    compare([n.grad for n in xn], expected_x)

# A shared intermediate has several downstream paths, including a repeated edge.
data = rng.normal(size=(3, 2))
x = Node(data)
a = x.exp()
loss = (a * a + a).sum()
loss.backward()
compare(x.grad, finite_difference(lambda v: np.sum(np.exp(v) ** 2 + np.exp(v)), data))

# Broadcasted bias gradients must sum over the batch axis.
weights = rng.normal(size=(4, 3))
bias = rng.normal(size=(4, 1))
xdata = rng.normal(size=(3, 5))
wn, bn, xn = Node(weights), Node(bias), Node(xdata)
y = wn @ xn + bn
(y * y).sum().backward()
for actual, initial, fun in [
    (wn.grad, weights, lambda v: np.sum((v @ xdata + bias) ** 2)),
    (bn.grad, bias, lambda v: np.sum((weights @ xdata + v) ** 2)),
    (xn.grad, xdata, lambda v: np.sum((weights @ v + bias) ** 2)),
]:
    compare(actual, finite_difference(fun, initial))

# Compare every parameter and input gradient of a two-layer network to PyTorch.
values = [rng.normal(size=s) for s in ((3, 1), (4, 3), (2, 4), (4, 1), (2, 1))]
nodes = [Node(v.copy()) for v in values]
auto['two_layer_net'](*nodes).backward()
tensors = [torch.tensor(v, dtype=torch.float64, requires_grad=True) for v in values]
x, W1, W2, b1, b2 = tensors
y = torch.sigmoid(W2 @ torch.sigmoid(W1 @ x + b1) + b2)
(y * y).sum().backward()
for node, tensor in zip(nodes, tensors):
    compare(node.grad, tensor.grad.numpy())

regression = definitions(6, [5, 10, 15, 22, 27])
X = rng.normal(size=(30, 4))
w, target = rng.normal(size=4), rng.normal(size=30)
compare(regression['gradient_of_mse'](X, w, target), finite_difference(lambda v: regression['mse_loss'](X, v, target), w))
Xwhite, mean, transform = regression['decorrelate_features'](X)
np.testing.assert_allclose(Xwhite.mean(axis=0), 0, atol=1e-12)
np.testing.assert_allclose(Xwhite.T @ Xwhite / len(X), np.eye(4), atol=4e-6)
checks += 2
initial = w.copy()
hist, losses = regression['gradient_descent'](X, target, initial, 0.05, 200)
assert np.array_equal(initial, w) and hist.shape == (201, 4)
assert losses[-1] < losses[0]
checks += 2

summary = {'checks': checks, 'passed': checks, 'max_gradient_error': max_error,
           'methods': ['central finite differences', 'PyTorch gradient comparison',
                       'shared-node and broadcast cases', 'whitening covariance', 'descent convergence']}
(WORK / 'training-network' / 'independent.json').write_text(json.dumps(summary, indent=2) + '\n')
print(json.dumps(summary))
