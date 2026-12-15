# Author: Jonathan Siegel
#
# Implements the Dirichlet-Neumann map on one side of the square with a given diffusion tensor.
# The values on square are interpolated trigonometrically and assumed to vanish at the corners.
# The normal derivatives are given on a grid of the same size and are represented again by trigonometric
# polynomials which vanish at the corners.

import numpy as np

from .darcy_solver_2d import (uniform_grid_solver_scalar, uniform_grid_solver_tensor,
                              _next_fast_size, _signed_frequencies, extend_fft, project_fft,
                              extend_coefficients, extend_antisymmetrically,
                              _Backend, _backend_of, _resolve, _to_backend, gpu_available)

def single_side_dirichlet_neumann_map(bdy_vals, a, f, device=None):
  """Calculates the Dirichlet-Neumann map on the square with the given diffusion coefficients.

   The conormal derivative is computed weakly: against the boundary sine basis
   sin(k pi x), it equals the energy pairing a(u_h, (1-y) sin(k pi x)) minus
   (f, (1-y) sin(k pi x)), with u_h the Galerkin solution. The returned values are
   the nodal values on the interior boundary grid of the L2 projection of that flux
   onto the sine space.

   Inputs:
     bdy_vals: boundary values on bottom side of the square
     a: scalar darcy coefficients
     f: additional RHS
     device: None uses a GPU when one is available, "cpu" forces the CPU, "cuda" requires a GPU

   Output:
     Neumann data on the bottom of the square.
  """
  b = _resolve(device)
  bdy_vals = b.asarray(bdy_vals)
  a = b.asarray(a)
  n, = bdy_vals.shape
  f = None if f is None else b.asarray(f)

  # Prepare the rhs of the Darcy equation and solve for the interior correction.
  rhs = prepare_darcy_rhs(bdy_vals, a, device=device)
  if f is not None:
    rhs = rhs + f
  sol = uniform_grid_solver_scalar(a, rhs, device=device)

  # Sine transform between nodal values and sine coefficients on the interior grid.
  x = np.arange(1, n + 1) / (n + 1)
  transform = _to_backend(b, (2.0 / (n + 1)) * np.sin(np.pi * np.outer(x, np.arange(1, n + 1))))
  g_coeff = transform @ bdy_vals
  v_coeff = transform @ sol @ transform

  # Fourier moments of the piecewise bilinear coefficient a against the cell hats:
  # X (x-direction), Yc (cos in y), Ys ((1-y) sin in y).
  cells = n + 1
  X = [_to_backend(b, m) for m in _cell_trig_moments(n, np.arange(2 * n + 1), np.cos)]
  Yc = [_to_backend(b, m) for m in _cell_trig_moments(n, np.arange(n + 1), np.cos)]
  Ys = [_to_backend(b, m) for m in _cell_trig_moments(n, np.arange(n + 1), np.sin, weight=lambda y: 1.0 - y)]
  B0 = _contract_moments(a, X, Yc, b)  # int a cos(m pi x) cos(l pi y)
  B1 = _contract_moments(a, X, Ys, b)  # int a (1-y) cos(m pi x) sin(l pi y)
  W2 = [_to_backend(b, m[:, 0]) for m in _cell_trig_moments(n, [0], np.cos, weight=lambda y: (1.0 - y) ** 2)]
  A2 = b.zeros((2 * n + 1,))
  for p in range(2):
    for q in range(2):
      A2 = A2 + X[p].T @ a[p:p + cells, q:q + cells] @ W2[q]

  # Assemble the weak conormal flux against sin(i pi x) (i = 1..n).
  i = _to_backend(b, np.arange(1, n + 1, dtype=float))
  diff = _to_backend(b, np.abs(np.arange(1, n + 1)[:, None] - np.arange(1, n + 1)[None, :]))
  total = _to_backend(b, np.arange(1, n + 1)[:, None] + np.arange(1, n + 1)[None, :])
  column = _to_backend(b, np.broadcast_to(np.arange(n)[None, :], (n, n)))

  # Lift-lift term a((1-y) g, (1-y) sin(i pi x)).
  A0 = B0[:, 0]
  F2 = 0.5 * (A2[diff] + A2[total])
  F0 = 0.5 * (A0[diff] - A0[total])
  flux = ((np.pi ** 2) * i[:, None] * i[None, :] * F2 + F0) @ g_coeff

  # Interior correction terms a(v, (1-y) sin(i pi x)), v = sum_k,l v_coeff[k,l] sin(k pi x) sin(l pi y).
  Z1 = B1[:, 1:] @ (i[:, None] * v_coeff).T
  flux = flux + 0.5 * np.pi ** 2 * i * (Z1[diff, column].sum(axis=1) + Z1[total, column].sum(axis=1))
  Z0 = B0[:, 1:] @ (v_coeff * i[None, :]).T
  flux = flux - 0.5 * np.pi * (Z0[diff, column].sum(axis=1) - Z0[total, column].sum(axis=1))

  # Forcing term (f, (1-y) sin(i pi x)).
  if f is not None:
    f_coeff = transform @ f @ transform
    flux = flux - (0.5 / np.pi) * (f_coeff @ (1.0 / i))

  # Return the nodal values of the boundary flux, projected onto the sine space.
  return (n + 1) * (transform @ flux)

def _cell_trig_moments(n, frequencies, trig, weight=None, points=16):
  """Integrals of the linear nodal hats on each coefficient cell against trig(k pi t) times a weight.

   The coefficient grid has n+2 nodes, hence n+1 cells on [0,1]. Gauss-Legendre
   quadrature on each cell is exact for the linear hat times the weight and the
   trigonometric polynomial (points resolves the highest frequency used by the map).

   Inputs:
     n: number of interior grid points
     frequencies: integer wave numbers k of trig(k pi t)
     trig: np.cos or np.sin
     weight: optional function of the cell quadrature coordinates
     points: number of Gauss-Legendre points per cell

   Output:
     two arrays of shape (n+1, len(frequencies)) holding the integrals against the
     left and right linear hats of each cell.
  """
  nodes, weights = np.polynomial.legendre.leggauss(points)
  t = 0.5 * (nodes + 1.0)
  weights = 0.5 * weights
  cells = n + 1
  wave = np.pi * np.asarray(frequencies, dtype=float)
  left = np.zeros((cells, wave.size))
  right = np.zeros((cells, wave.size))
  chunk = max(1, min(cells, 200000 // (points * max(1, wave.size))))
  for start in range(0, cells, chunk):
    stop = min(start + chunk, cells)
    y = (np.arange(start, stop)[:, None] + t[None, :]) / cells
    basis = trig(y[:, :, None] * wave[None, None, :])
    w = weights[None, :] / cells
    if weight is not None:
      w = w * weight(y)
    left[start:stop] = (basis * (w * (1.0 - t)[None, :])[:, :, None]).sum(axis=1)
    right[start:stop] = (basis * (w * t[None, :])[:, :, None]).sum(axis=1)
  return left, right

def _contract_moments(a, X, Y, b):
  """Contracts piecewise bilinear coefficients with cell moments in x and y."""
  cells = X[0].shape[0]
  out = b.zeros((X[0].shape[1], Y[0].shape[1]))
  for p in range(2):
    for q in range(2):
      out = out + X[p].T @ a[p:p + cells, q:q + cells] @ Y[q]
  return out

def prepare_darcy_rhs(bdy_vals, a, device=None):
  """The boundary values are given on one side of the square. The corresponding matching function is obtained from
     these boundary values via sin interpolation and tensor product with a linear function in the orthogonal direction.
     This function calculates the projection onto the two dimensional sin space of the Darcy operator applied to
     the matching function. The coefficients are as usual assumed to be given by piecewise bilinear interpolation
     from point values on a grid.

   Inputs:
     bdy_vals: boundary values on one side of the square
     a: scalar darcy coefficients

   Output:
     Projection of the Darcy operator applied to the matching function.
  """
  b = _resolve(device) if device is not None else _backend_of(a)
  bdy_vals = b.asarray(bdy_vals)
  a = b.asarray(a)
  # Determine correct sizes for the grids to ensure correct products.
  n, = bdy_vals.shape
  large_n = _next_fast_size(4*n+7)

  # Set up the transverse part of the tensor product.
  bdy_fft = b.fft1(extend_antisymmetrically_one_dim(bdy_vals))
  extended_bdy_fft = b.complex_zeros((2*n+2,2*n+2))
  extended_bdy_fft[:,0] = bdy_fft
  bdy_tensor_fft = extend_fft(extended_bdy_fft, large_n, large_n)

  # Set up the derivative multipliers in the x,y-directions.
  x_factors = np.pi * 1.0j * np.minimum(np.arange(large_n), np.arange(large_n,0,-1)) * np.where(np.arange(large_n) > np.arange(large_n,0,-1), -1.0, 1.0)
  y_factors = np.pi * 1.0j * np.minimum(np.arange(large_n), np.arange(large_n,0,-1)) * np.where(np.arange(large_n) > np.arange(large_n,0,-1), -1.0, 1.0)
  factx, facty = b.meshgrid(_to_backend(b, x_factors), _to_backend(b, y_factors))

  # Apply derivative in the x-direction and move to real space.
  bdy_tensor = b.ifft(bdy_tensor_fft)
  bdy_tensor_x_der = b.ifft(bdy_tensor_fft * factx)

  # Prepare diffusion coefficients for multiplication.
  a11 = prepare_a_symmetrically(a, n)
  a22 = extend_coefficients(a, n, n)

  # Calculate the RHS
  out_grad_u_x = a11 * bdy_tensor_x_der
  out_grad_u_y = -1.0 * a22 * bdy_tensor 

  # Return to Fourier space and calculate the divergence.
  new_fft_x = b.fft(out_grad_u_x)
  new_fft_y = b.fft(out_grad_u_y)
  out_fft = factx * new_fft_x + facty * new_fft_y

  # Project back onto the original space of trigonometric polynomials.
  out_fft = project_fft(out_fft, 2*n + 2, 2*n + 2)

  # Project onto the sin space (of antisymmetric functions on the larger grid).
  extended_out_u = b.ifft(out_fft)
  out_u = (1.0/4.0)*(extended_out_u[1:n+1, 1:n+1] + extended_out_u[:n+1:-1, :n+1:-1] - extended_out_u[1:n+1, :n+1:-1] - extended_out_u[:n+1:-1, 1:n+1])

  return out_u

def prepare_a_symmetrically(a, n):
  """Calculates the projection onto a 2n x 2n Fourier grid of the diffusion coefficient (extended symmetrically)
     times the linear part of the tensor product (extended antisymmetrically). 
     This should be used for the a11 tensor coefficient times the x-derivative.

   Inputs:
     a: diffusion coefficient
     n: half grid size

   Output:
     Projection of the diffusion coefficient times the linear part of the tensor product.
  """
  b = _backend_of(a)
  # First extend symmetrically in x and y. Leave out the bottom row where the jump in the multiplier occurs (to be dealt with later).
  an, bn = a.shape
  extended_a = b.zeros((2*an-2,2*bn-2))
  extended_a[0:an,1:bn] = a[:, 1:]
  extended_a[an:,1:bn] = a[-2:0:-1, 1:]
  extended_a[0:an, bn:] = a[:,-2:0:-1]
  extended_a[an:, bn:] = a[-2:0:-1, -2:0:-1]
  an, bn = extended_a.shape

  # Construct exact Fourier coefficients of both nodal product functions.
  large_n = 4*n + 7
  ind = np.minimum(np.arange(large_n), np.arange(large_n,0,-1)) * np.where(np.arange(large_n) > np.arange(large_n,0,-1), -1.0, 1.0)

  x_lin = np.zeros_like(ind, dtype=complex)

  x_lin[0] = 1.0
  x_lin[1:] = an * an * (1.0 / (np.pi * np.pi * ind[1:] * ind[1:])) * np.sin(np.pi * (ind[1:] / an)) * np.sin(np.pi * (ind[1:] / an))

  y_lin = np.zeros_like(ind, dtype=complex)
  y_quad = np.zeros_like(ind, dtype=complex)
  
  y_lin[0] = 1.0
  y_lin[1:] = bn * bn * (1.0 / (np.pi * np.pi * ind[1:] * ind[1:])) * np.sin(np.pi * (ind[1:] / bn)) * np.sin(np.pi * (ind[1:] / bn))

  y_quad[1:] = (-1.0j * bn * bn / (np.pi * np.pi * np.pi * ind[1:] * ind[1:] * ind[1:])) * (-1.0 + np.cos(2.0 * np.pi * ind[1:] / bn) + np.pi * ind[1:] * np.sin(2.0 * np.pi * ind[1:] / bn) / bn)

  # Define the gather operation to more efficiently implement products.
  row = _signed_frequencies(large_n) % an
  column = _signed_frequencies(large_n) % bn
  def gather(transform):
    return b.gather(transform, row, column)

  # Introduce factors for implementing the linear decay of the tensor product factor.
  _, lin_fact = np.meshgrid(np.ones((an)), np.linspace(1.0, -1.0, bn, endpoint=False), indexing='ij')

  # Calculate Fourier transforms for a and its linear product.
  lin_fact = _to_backend(b, lin_fact)
  a_trans = b.fft(extended_a)
  a_trans_prod = b.fft(extended_a * lin_fact)

  # Calculate the Fourier space products
  x_comp, y_comp = np.meshgrid(x_lin, y_lin, indexing='ij')
  fourier_out_one = x_comp * y_comp
  fourier_out_one = fourier_out_one * gather(a_trans_prod)

  x_comp, y_comp = np.meshgrid(x_lin, y_quad, indexing='ij')
  fourier_out_two = x_comp * y_comp
  fourier_out_two = fourier_out_two * gather(a_trans)

  # Next, we must handle the boundary part of the a's.
  boundary_a = b.zeros((an, bn))
  an, bn = a.shape
  boundary_a[0:an, 0] = a[:, 0]
  boundary_a[an:, 0] = a[-2:0:-1, 0]
  an, bn = boundary_a.shape

  y_jump = np.zeros_like(ind, dtype=complex)
  y_jump[1:] = y_quad[1:] + bn * bn * (0.5j / (np.pi * np.pi * ind[1:] * ind[1:])) * np.sin(2.0 * np.pi * (ind[1:] / bn)) - 1.0j * bn / (np.pi * ind[1:])

  # Calculate boundary Fourier transform of the a's.
  a_trans_boundary = b.fft(boundary_a)

  # Calculate boundary Fourier space products
  x_comp, y_comp = np.meshgrid(x_lin, y_jump, indexing='ij')
  fourier_out_bdy = x_comp * y_comp
  fourier_out_bdy = fourier_out_bdy * gather(a_trans_boundary)

  fourier_out = fourier_out_one + fourier_out_two + fourier_out_bdy

  # Extend the fft to a grid large enough for the product, with small prime factors.
  fourier_out = extend_fft(fourier_out, _next_fast_size(large_n), _next_fast_size(large_n))

  # Return a in real space.
  return b.ifft(fourier_out)
  
def extend_antisymmetrically_one_dim(vals):
  """Extends a given one-dimensional function antisymmetrically.

   Inputs:
     vals

   Output:
     antisymmetrically extended function.
  """
  b = _backend_of(vals)
  n = vals.shape[0]
  output = b.zeros((2*n+2))
  output[1:n+1] = vals
  output[n+2:] = -1.0 * vals[::-1]
  return output

if __name__ == '__main__':
  s = np.array([1,2,3,4,5])
  a = np.ones((10, 10))
  f = np.zeros((5, 5))
  print(single_side_dirichlet_neumann_map(s, a, f))
