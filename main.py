import time
from tqdm.auto import tqdm

import jax

import os, struct, gzip
from pathlib import Path
import urllib.request

import jax.numpy as jnp
from kan import init_params, train_step_cls, train_step_regr

import optax

from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms


tfm = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.1307,), std=(0.3081,))
])

train_ds = datasets.MNIST(root="~/.cache/torch/mnist", train=True, download=True, transform=tfm)

train_loader = DataLoader(train_ds, batch_size=64, shuffle=True,  drop_last=True,  num_workers=16)


def torch_to_jax(batch):
    x_t, y_t = batch
    x = jnp.asarray(x_t.numpy())
    y = jnp.asarray(y_t.numpy().astype(jnp.int32))
    return x, y



def get_dataset():
    x = jnp.linspace(0, 1, 100)
    y = jnp.linspace(0, 1, 100)
    return jnp.stack([x, y], axis=1), ((2 * jnp.sin(12 * jnp.exp(2 * x)) - 1) + (2 * jnp.cos(12 * jnp.exp(2 * y)) - 1)) / 2


if __name__ == '__main__':
    key = jax.random.PRNGKey(0)

    # xs, ys, _, _ = load_mnist()
    
    params, knots, degrees = init_params(key, [784, 100, 10], 16, 3, xrange=(0, 1), margin=0.5)

    lr = 3e-4

    optimizer = optax.adamw(learning_rate=lr)
    opt_state = optimizer.init(params)

    xs, ys = torch_to_jax(next(iter(train_loader)))  
    xs = xs.reshape(-1, 784)

    start_time = time.time()

    print("Testing JIT time")
    train_step_cls(params, knots, degrees, opt_state, xs, ys, optimizer)
    print(f"Compilation took {time.time() - start_time}")

    for i in tqdm(range(2000)):

        for batch in train_loader:
            xs, ys = torch_to_jax(batch)     
            xs = xs.reshape(-1, 784)
        
            params, opt_state, loss = train_step_cls(params, knots, degrees, opt_state, xs, ys, optimizer)

        if i % 10 == 0:
            print(f"Epoch {i}, loss = {loss:.5f}")
