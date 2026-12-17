# Author: Jonathan Siegel
#
# Implements the Dirichlet-Neumann map on one side of the square with a given diffusion tensor.
# The values on square are interpolated trigonometrically and assumed to vanish at the corners.
# The normal derivatives are given on a grid of the same size and are represented again by trigonometric
# polynomials which vanish at the corners.

import numpy as np

from .darcy_solver_2d import (uniform_grid_solver_scalar, uniform_grid_solver_tensor,
                              _uniform_grid_solver_scalar_batch,
                              _next_fast_size, _signed_frequencies, extend_fft, project_fft,
                              extend_coefficients, extend_antisymmetrically,
                              _Backend, _backend_of, _resolve, _to_backend, gpu_available)

def single_side_dirichlet_neumann_map(bdy_vals, a, f, device=None):
  """Calculates the Dirichlet-Neumann map on the square with the given diffusion coefficients.

   The conormal derivative is computed weakly: against the boundary sine basis
   sin(k pi x), it equals the energy pairing a(u_h, (1-y) sin(k pi x)) minus
   (f, (1-y) sin(k pi x)), with u_h the Galerkin solution. The pairing is
   evaluated in Fourier space: the gradients and the coefficient factors are
   multiplied on the padded grid and the Fourier coefficients in x are read off
   by FFTs. The returned values are the nodal values on the interior boundary
   grid of the L2 projection of that flux onto the sine space.

   Inputs:
     bdy_vals: boundary values on bottom side of the square; leading dimensions are batched
     a: scalar darcy coefficients
     f: additional RHS
     device: None uses a GPU when one is available, "cpu" forces the CPU, "cuda" requires a GPU

   Output:
     Neumann data on the bottom of the square.
  """
  b = _resolve(device)
  bdy_vals = b.asarray(bdy_vals)
  a = b.asarray(a)
  n = bdy_vals.shape[-1]
  f = None if f is None else b.asarray(f)

  # Solve for the interior correction, reusing the lifting and coefficient
  # representations already assembled for its right hand side.
  rhs, bdy_tensor, bdy_tensor_x_der, a1, a0, x_factors = _lifting_terms(bdy_vals, a, device)
  if f is not None:
    rhs = rhs + f
  if bdy_vals.ndim == 1:
    sol = uniform_grid_solver_scalar(a, rhs, device=device)
  else:
    sol = _uniform_grid_solver_scalar_batch(a, rhs, device=device)

  # Derivatives of the interior correction on the padded grid.
  large_n = x_factors.shape[0]
  sol_fft = extend_fft(b.fft(extend_antisymmetrically(sol)), large_n, large_n)
  factors = _to_backend(b, x_factors)
  sol_x_der = b.ifft(sol_fft * factors[:, None])
  sol_y_der = b.ifft(sol_fft * factors[None, :])

  # y-average of a(x,y) (1-y)^2: nodal values at the x nodes of the coefficient grid.
  grid = 2*n + 2
  nodes = a @ _to_backend(b, _ramp_squared_weights(n))
  a2_ext = b.xp.concatenate((nodes, nodes[-2:0:-1]))
  signed = _signed_frequencies(large_n)
  hat = np.zeros(large_n, dtype=complex)
  hat[0] = 1.0
  nz = signed != 0
  hat[nz] = (grid * grid / (np.pi * np.pi * signed[nz].astype(float) ** 2)
             * np.sin(np.pi * signed[nz] / grid) ** 2)
  a2_coeff = _to_backend(b, hat) * b.fft1(a2_ext)[_to_backend(b, signed % grid)]
  a2_bar = b.ifft1(a2_coeff)

  # The weak flux against sin(i pi x) is the integral of
  #   a(1-y)^2 g'(x) cos(i pi x) + a(1-y) v_x cos(i pi x) + a(g(x) - v_y) sin(i pi x),
  # so its Fourier coefficients in x are those of the y-averaged products.
  flux_x = b.fft1(a2_bar * bdy_tensor_x_der[..., 0] + (a1 * sol_x_der).mean(axis=-1))
  flux_y = b.fft1((a0 * (bdy_tensor - sol_y_der)).mean(axis=-1))
  k = _to_backend(b, np.arange(1, n + 1, dtype=float))
  flux = np.pi * k * flux_x[..., 1:n+1].real + 1.0j * flux_y[..., 1:n+1]

  # Forcing term (f, (1-y) sin(i pi x)).
  if f is not None:
    f_coeff = b.fft(extend_antisymmetrically(f))
    inv_k = _to_backend(b, 1.0 / np.arange(1, n + 1, dtype=float))
    flux = flux + (2.0 / np.pi) * b.xp.sum(f_coeff[..., 1:n+1, 1:n+1].real * inv_k, axis=-1)

  # Transform the flux coefficients back to nodal values 2 sum_i flux_i sin(i pi x).
  flux = flux.real
  spectrum = b.complex_zeros(flux.shape[:-1] + (2*n+2,))
  spectrum[..., 1:n+1] = -1.0j * flux
  spectrum[..., n+2:] = 1.0j * flux[..., ::-1]
  return b.ifft1(spectrum)[..., 1:n+1]

def single_side_dirichlet_neumann_matrix(m, n, a, device=None):
  """Calculates the full single-side Dirichlet-Neumann matrix on the square.

   The boundary space is the nodal sin polynomials on the m equally spaced
   interior boundary nodes x_j = j/(m+1), j = 1..m. Each column is obtained by
   lifting the trigonometric polynomial of a standard basis vector from the
   m-point grid to the n-point grid, applying single_side_dirichlet_neumann_map,
   and projecting the resulting sin polynomial back to the m-point grid. All
   columns are solved as one batch; for large padded grids the batch is split
   into memory-bounded chunks, each processed with batched array operations and
   FFTs on the GPU.

   Inputs:
     m: number of equally spaced nodes on the boundary
     n: number of interior grid points in each coordinate direction (n >= m)
     a: scalar darcy coefficients on the (n+2) x (n+2) nodal grid
     device: None uses a GPU when one is available, "cpu" forces the CPU, "cuda" requires a GPU

   Output:
     (m, m) array of the weak Dirichlet-Neumann map in the nodal sine basis.
  """
  if not isinstance(m, int) or isinstance(m, bool) or m < 1:
    raise ValueError("m must be a positive integer")
  if not isinstance(n, int) or isinstance(n, bool) or n < 1:
    raise ValueError("n must be a positive integer")
  if n < m:
    raise ValueError("n must be at least m to lift the boundary sine basis")
  b = _resolve(device)
  a = b.asarray(a)
  if a.shape != (n + 2, n + 2):
    raise ValueError("a must be given on the (n+2) x (n+2) nodal grid")

  # Lift every standard basis vector of the m-point sine space to the n-point
  # grid; row j is the boundary data for column j of the matrix. The map and
  # solver process all rows as one batch, split only to bound padded-grid memory.
  lifted = _resize_sine_polynomials(_to_backend(b, np.eye(m)), n, b)
  large_n = _next_fast_size(4*n+7)
  max_batch = max(1, min(m, (256 * 1024 * 1024) // (large_n * large_n * 16)))
  if max_batch >= m:
    flux_n = single_side_dirichlet_neumann_map(lifted, a, None, device=device)
  else:
    flux_n = b.zeros((m, n))
    for start in range(0, m, max_batch):
      stop = min(start + max_batch, m)
      flux_n[start:stop] = single_side_dirichlet_neumann_map(lifted[start:stop], a, None, device=device)

  # Project the n-point flux polynomials back to the m-point sine space; row j
  # is column j of the matrix.
  return _resize_sine_polynomials(flux_n, m, b).T

def _resize_sine_polynomials(values, target, b):
  """Changes the grid size of rows of nodal sin polynomial values.

   values has shape (batch, source), each row giving nodal values of a sin
   polynomial on source equally spaced interior nodes. The Fourier transform is
   zero-padded (if target > source) or truncated (if target < source) along the
   last axis and inverted on the target grid. All rows are processed with one
   batched FFT, so the operation parallelizes directly on a GPU.
  """
  values = b.asarray(values)
  batch, source = values.shape
  extended = b.zeros((batch, 2*source + 2))
  extended[:, 1:source+1] = values
  extended[:, source+2:] = -values[:, ::-1]
  spectrum = b.fft1(extended)
  modes = min(source, target)
  resized = b.complex_zeros((batch, 2*target + 2))
  resized[:, :modes+1] = spectrum[:, :modes+1]
  resized[:, 2*target+2-modes:] = spectrum[:, 2*source+2-modes:]
  return b.ifft1(resized)[:, 1:target+1]

def _ramp_squared_weights(n):
  """Integrals of the linear nodal hats on [0,1] against (1-y)^2."""
  nodes, weights = np.polynomial.legendre.leggauss(4)
  t = 0.5 * (nodes + 1.0)
  weights = 0.5 * weights
  h = 1.0 / (n + 1)
  y = (np.arange(n + 1)[:, None] + t[None, :]) * h
  w = (1.0 - y) ** 2 * weights[None, :] * h
  out = np.zeros(n + 2)
  out[:-1] += (w * (1.0 - t[None, :])).sum(axis=1)
  out[1:] += (w * t[None, :]).sum(axis=1)
  return out

def _lifting_terms(bdy_vals, a, device=None):
  """Shared setup for prepare_darcy_rhs and the weak Dirichlet-Neumann map.

   Leading dimensions of bdy_vals are batched. Returns the projected Darcy
   operator applied to the boundary lifting, the lifting tensor and its
   x-derivative on the padded grid, the Fourier representations of a(1-y) and
   a, and the derivative multiplier in x.
  """
  b = _resolve(device) if device is not None else _backend_of(a)
  bdy_vals = b.asarray(bdy_vals)
  a = b.asarray(a)
  # Determine correct sizes for the grids to ensure correct products.
  n = bdy_vals.shape[-1]
  batch_shape = bdy_vals.shape[:-1]
  large_n = _next_fast_size(4*n+7)

  # Set up the transverse part of the tensor product.
  bdy_fft = b.fft1(extend_antisymmetrically_one_dim(bdy_vals))
  extended_bdy_fft = b.complex_zeros(batch_shape + (2*n+2,2*n+2))
  extended_bdy_fft[..., :, 0] = bdy_fft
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
  out_u = (1.0/4.0)*(extended_out_u[..., 1:n+1, 1:n+1] + extended_out_u[..., :n+1:-1, :n+1:-1] - extended_out_u[..., 1:n+1, :n+1:-1] - extended_out_u[..., :n+1:-1, 1:n+1])

  return out_u, bdy_tensor, bdy_tensor_x_der, a11, a22, x_factors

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
  return _lifting_terms(bdy_vals, a, device)[0]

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

   Leading dimensions of vals are batched.
   Inputs:
     vals

   Output:
     antisymmetrically extended function.
  """
  b = _backend_of(vals)
  n = vals.shape[-1]
  output = b.zeros(vals.shape[:-1] + (2*n+2,))
  output[..., 1:n+1] = vals
  output[..., n+2:] = -1.0 * vals[..., ::-1]
  return output

if __name__ == '__main__':
  s = np.array([1,2,3,4,5])
  a = np.ones((10, 10))
  f = np.zeros((5, 5))
  print(single_side_dirichlet_neumann_map(s, a, f))
