import optax

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt

from functools import partial

from tqdm.auto import tqdm

def bspline_basis(i, degree, knots, x):
    if degree == 0:
        return jnp.where((x >= knots[i]) & (x < knots[i + 1]), 1.0, 0.0)
    
    left_coef = jnp.where(
        knots[i + degree] == knots[i], 
        0.0,
        (x - knots[i]) / (knots[i + degree] - knots[i])
    )
    left_term = left_coef * bspline_basis(i, degree - 1, knots, x)
    
    right_coef = jnp.where(
        knots[i + degree + 1] == knots[i + 1],
        0.0,
        (knots[i + degree + 1] - x) / (knots[i + degree + 1] - knots[i + 1])
    )
    right_term = right_coef * bspline_basis(i + 1, degree - 1, knots, x)
    
    return left_term + right_term


def simple_spline(x, coefficients, knots, degree):
    result = 0.0
    num_basis = len(coefficients)
    
    for i in range(num_basis):
        basis_value = bspline_basis(i, degree, knots, x)
        result += coefficients[i] * basis_value
    
    return result


def create_knots(num_basis, degree):
    num_knots = num_basis + degree + 1
    return jnp.linspace(-0.5, 1.5, num_knots)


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
    
    knots = create_knots(num_basis, degree)
    print(f"Узлы: {knots}")
    
    params = jax.random.normal(key, shape=(num_basis, ))
    
    x_vals = jnp.linspace(0, 1, 100)
    
    spline_func = jax.vmap(lambda x: simple_spline(x, params, knots, degree))
    
    y_vals_init = spline_func(x_vals)

    xs, ys = get_dataset()

    lr = 1e-3

    optimizer = optax.adam(learning_rate=lr)
    opt_state = optimizer.init(params)

    for i in tqdm(range(20000)):
        
        loss, grads = jax.value_and_grad(loss_fn)(params, knots, degree, xs, ys)

        updates, opt_state = optimizer.update(grads, opt_state, params)

        params = optax.apply_updates(params, updates)

        # params -= grad * lr

        if i % 100 == 0:
            print(f"Epoch = {i}, loss = {loss:.4f}")

    y_vals_after_train = spline_func(x_vals)

    plt.figure(figsize=(12, 4))
    plt.plot(x_vals, y_vals_init, label='Initial spline')
    plt.plot(x_vals, y_vals_after_train, label='Final spline')
    plt.plot(xs, ys, label='Dataset')

    plt.legend()

    plt.savefig("yo.png")
    

