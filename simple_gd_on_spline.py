import optax

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt

from functools import partial

from tqdm.auto import tqdm

from spline import simple_spline, create_knots

def get_dataset():
    x = jnp.linspace(0, 1, 100)

    return x, 2 * jnp.sin(12 * x) - 1


@partial(jax.jit, static_argnames=['degree'])
def loss_fn(params, knots, degree, x, y):
    spline_func = jax.vmap(lambda xi: simple_spline(xi, params, knots, degree))
    
    predictions = spline_func(x)
    
    return jnp.mean((predictions - y) ** 2)

if __name__ == "__main__":

    key = jax.random.key(0)

    num_basis = 10
    degree = 3
    
    knots = create_knots(num_basis, degree, (0, 1), margin=0.5)
    
    params = jax.random.normal(key, shape=(num_basis, ))
    
    x_vals = jnp.linspace(0, 1, 100)
    
    spline_func = jax.vmap(lambda x: simple_spline(x, params, knots, degree))
    
    y_vals_init = spline_func(x_vals)

    xs, ys = get_dataset()

    lr = 1e-3

    schedule = optax.cosine_decay_schedule(
        init_value=1e-3,
        decay_steps=30000,
        alpha=0.1
    )
    optimizer = optax.adamw(learning_rate=schedule)
    opt_state = optimizer.init(params)

    for i in tqdm(range(20000)):
        
        loss, grads = jax.value_and_grad(loss_fn)(params, knots, degree, xs, ys)

        updates, opt_state = optimizer.update(grads, opt_state, params)

        params = optax.apply_updates(params, updates)

        # params -= grad * lr

        if i % 100 == 0:
            print(f"Epoch = {i}, loss = {loss:.8f}")

    y_vals_after_train = spline_func(x_vals)

    plt.figure(figsize=(12, 4))
    plt.plot(x_vals, y_vals_init, label='Initial spline')
    plt.plot(x_vals, y_vals_after_train, label='Final spline')
    plt.plot(xs, ys, label='Dataset')

    plt.legend()

    plt.savefig("yo.png")
    