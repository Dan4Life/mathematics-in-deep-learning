from pathlib import Path
import os
import json
import nbformat
from nbclient import NotebookClient

WORK = Path(__file__).resolve().parent
STAGE = WORK.parent
task = next((STAGE / 'Training a Network').glob('9.*'))
os.environ['PYTHONPATH'] = str(STAGE) + os.pathsep + os.environ.get('PYTHONPATH', '')
output = WORK / 'training-network'
output.mkdir(exist_ok=True)
nb = nbformat.read(task / 'task.ipynb', as_version=4)
nb.cells[1].source = nb.cells[1].source.replace('IS_UNITTEST = True', 'IS_UNITTEST = False')
nb.cells[1].source += '\n# Keep this recorded experiment reproducible on CPU.\ntorch.set_num_threads(1)\n'
nb.cells.append(nbformat.v4.new_code_cell('''
import json
from pathlib import Path
with torch.no_grad():
    final_train_mse = loss(sine_net(x_train), y_train).item()
    final_validation_mse = loss(sine_net(x_validation), y_validation).item()
    initial_validation_mse = float(np.mean((answer['init_pred'] - y_validation.numpy()) ** 2))
metrics = {
    'seed': seed, 'steps': n_steps,
    'initial_training_mse': training_losses[0],
    'final_training_mse': final_train_mse,
    'initial_validation_mse': initial_validation_mse,
    'final_validation_mse': final_validation_mse,
    'device': 'cpu', 'dtype': str(torch.get_default_dtype()),
}
assert np.isfinite(list(metrics[k] for k in metrics if 'mse' in k)).all()
assert final_train_mse < training_losses[0]
assert final_validation_mse < initial_validation_mse
print(json.dumps(metrics, indent=2))
''' + f"\nPath({str(output / 'full-training-metrics.json')!r}).write_text(json.dumps(metrics, indent=2) + '\\n', encoding='utf-8')\n" + '''
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(training_losses)
axes[0].set(xlabel='Optimization step', ylabel='Training MSE', yscale='log', title='AdamW: 1,000 training steps')
with torch.no_grad():
    predictions = sine_net(x_validation).numpy()
axes[1].plot(x_validation.numpy(), y_validation.numpy(), label='Clean sine')
axes[1].plot(x_validation.numpy(), predictions, label='Trained network')
axes[1].scatter(x_train.numpy(), y_train.numpy(), s=8, alpha=0.3, label='Noisy training data')
axes[1].set(xlabel='x', ylabel='y', title='Validation predictions')
axes[1].legend()
fig.tight_layout()
''' + f"\nfig.savefig({str(output / 'full-training.png')!r}, dpi=150)\nplt.show()\n"))
NotebookClient(nb, timeout=600, kernel_name='python3', resources={'metadata': {'path': str(task)}}).execute()
nbformat.write(nb, output / 'full-training-run.ipynb')
print((output / 'full-training-metrics.json').read_text())
