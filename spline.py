import jax.numpy as jnp

import jax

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
    num_basis = coefficients.shape[0]

    def compute_basis_i(i):
        return bspline_basis(i, degree, knots, x)
    
    indices = jnp.arange(num_basis)
    all_basis_values = jax.vmap(compute_basis_i)(indices)
    result = jnp.dot(coefficients, all_basis_values)
    return result


def create_knots(num_basis, degree, xrange, margin):
    num_knots = num_basis + degree + 1
    return jnp.linspace(xrange[0] - margin, xrange[1] + margin, num_knots)
