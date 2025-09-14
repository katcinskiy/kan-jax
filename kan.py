import optax

import jax
import jax.numpy as jnp

jax.config.update("jax_compilation_cache_dir", "./tmp/jax_cache")

from functools import partial

from tqdm.auto import tqdm

from spline import create_knots, bspline_basis

def init_layer_params(key, in_dim, out_dim, num_basis, degree, xrange, margin):
    kW, = jax.random.split(key, 1)
    W = jax.random.normal(kW, (in_dim, out_dim, num_basis)) * (1.0 / jnp.sqrt(num_basis))
    knots = create_knots(num_basis, degree, xrange, margin)
    params = {"W": W}
    return params, knots, degree

def init_params(key, dims, num_basis, degree, xrange=(0,1), margin=0.5):
    """
    dims: [in_dim, h1, h2, ..., out_dim]
    """
    keys = jax.random.split(key, len(dims) - 1)
    Ws = []
    knots = []
    degrees = []
    for (in_dim, out_dim), k in zip(zip(dims[:-1], dims[1:]), keys):
        w, knot, degree = init_layer_params(k, in_dim, out_dim, num_basis, degree, xrange, margin)
        Ws.append(w)
        knots.append(knot)
        degrees.append(degree)
    return tuple(Ws), tuple(knots), tuple(degrees)

def layer_apply(layer, x_vec, knots, degree):
    W = layer["W"]  # (in_dim, out_dim, num_basis)
    in_dim, out_dim, num_basis = W.shape
    
    def compute_all_basis_for_input(x_val):
        indices = jnp.arange(num_basis)
        return jax.vmap(lambda i: bspline_basis(i, degree, knots, x_val))(indices)
    
    all_basis = jax.vmap(compute_all_basis_for_input)(x_vec)
    
    out = jnp.einsum('ik,ijk->j', all_basis, W)
    return out

def model_apply(params, knots, degrees, x):
    y = x
    for p_layer, knot, degree in zip(params, knots, degrees):
        y = layer_apply(p_layer, y, knot, degree)
    return y

def model_apply_batch(params, knots, degrees, X):
    return jax.vmap(lambda x: model_apply(params, knots, degrees, x))(X)

def loss_fn_regr(params, knots, degrees, X, Y):
    pred = model_apply_batch(params, knots, degrees, X).squeeze(-1)
    return jnp.mean((pred - Y) ** 2)

def loss_fn_cls(params, knots, degrees, X, Y):
    logits = model_apply_batch(params, knots, degrees, X)
    
    logp = jax.nn.log_softmax(logits, axis=-1)
    nll = -logp[jnp.arange(X.shape[0]), Y]
    return jnp.mean(nll)

@partial(jax.jit, static_argnames=('optimizer', 'degrees'))
def train_step_regr(params, knots, degrees, opt_state, X, Y, optimizer):
    loss, grads = jax.value_and_grad(loss_fn_regr)(params, knots, degrees, X, Y)
    updates, opt_state = optimizer.update(grads, opt_state, params)
    params = optax.apply_updates(params, updates)
    return params, opt_state, loss

@partial(jax.jit, static_argnames=('optimizer', 'degrees'))
def train_step_cls(params, knots, degrees, opt_state, X, Y, optimizer):
    loss, grads = jax.value_and_grad(loss_fn_cls)(params, knots, degrees, X, Y)
    updates, opt_state = optimizer.update(grads, opt_state, params)
    params = optax.apply_updates(params, updates)
    return params, opt_state, loss

