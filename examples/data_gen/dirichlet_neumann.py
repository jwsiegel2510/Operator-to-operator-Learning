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

  # Prepare the rhs of the Darcy equation and solve.
  rhs = prepare_darcy_rhs(bdy_vals, a, device=device)
  if f is not None:
    rhs = rhs + b.asarray(f)
  sol = uniform_grid_solver_scalar(a, rhs, device=device)

  # Extract the Neumann data.
  sol = extend_antisymmetrically(sol)
  sol_fft = b.fft(sol)

  # Set up the derivative multipliers in the x,y-directions.
  large_n, _ = sol.shape
  y_factors = np.pi * 1.0j * np.minimum(np.arange(large_n), np.arange(large_n,0,-1)) * np.where(np.arange(large_n) > np.arange(large_n,0,-1), -1.0, 1.0)
  _, facty = b.meshgrid(_to_backend(b, np.ones_like(y_factors)), _to_backend(b, y_factors))

  # Calculate the y-derivatives of the solution.
  sol_y_der = b.ifft(facty * sol_fft)
  bdy_der = extend_antisymmetrically_one_dim(bdy_vals) - sol_y_der[:,0]

  # Multiply by a on the boundary and project onto the sin space.
  a_ext = extend_one_dim_coefficients(a[:,0], n)
  bdy_der_ext = b.ifft1(extend_fft_one_dim(b.fft1(bdy_der), _next_fast_size(4*n+7)))
  bdy_prod = a_ext * bdy_der_ext
  neumann_ext = b.ifft1(project_fft_one_dim(b.fft1(bdy_prod), 2*n + 2))
  return (1/2.0) * (neumann_ext[1:n+1] - neumann_ext[:n+1:-1])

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

def extend_symmetrically_one_dim(vals):
  """Extends a given one-dimensional function symmetrically.

   Inputs:
     vals

   Output:
     symmetrically extended function.
  """
  b = _backend_of(vals)
  n = vals.shape[0]
  output = b.zeros((2*n-2))
  output[0:n] = vals
  output[n:] = vals[-2:0:-1]
  return output

def extend_fft_one_dim(u_fft, n):
  """Performs an extension in Fourier space in one dimension. Required for multiplication on the boundary.

  args:
    u_fft: input Fourier transform
    n: output dimension

  returns:
    extended Fourier transform
  """
  b = _backend_of(u_fft)
  extended_fft = b.complex_zeros((n,))
  nu = u_fft.shape[0]

  # Determine largest odd number less than nu.
  n_odd = 2 * ((nu-1)//2) + 1

  # Fill in all of the Fourier modes except the potential middle frequency.
  extended_fft[0:n_odd // 2 + 1] += u_fft[0:n_odd // 2 + 1]
  extended_fft[:-(n_odd // 2)-1:-1] += u_fft[:-(n_odd // 2)-1:-1]

  # Split the middle Nyquist frequency.
  if nu % 2 == 0:
    extended_fft[nu // 2] += 0.5 * u_fft[nu//2]
    extended_fft[-(nu // 2)] += 0.5 * u_fft[nu//2]

  return extended_fft

def project_fft_one_dim(u_fft, n):
  """Performs a projection in Fourier space in one dimension. Required for multiplication on the boundary.

  args:
    u_fft: input Fourier transform
    n: output dimension

  returns:
    projected Fourier transform
  """
  b = _backend_of(u_fft)
  projected_fft = b.complex_zeros((n,))

  # Determine the smallest odd number larger than n.
  n_odd = 2 * (n // 2) + 1

  # Fill in the frequencies. For even n, the middle frequency is hit twice.
  projected_fft[0:n_odd // 2 + 1] += u_fft[0:n_odd // 2 + 1]
  projected_fft[:-(n_odd // 2)-1:-1] += u_fft[:-(n_odd // 2)-1:-1]

  return projected_fft

def extend_one_dim_coefficients(a, n):
  """Extends the diffusion coefficients in one dimension. This is required to multiply by the diffusion coefficient
     in order to calculate the correct Neumann data.

  args:
    a: input
    n: size of the solution grid.

  returns:
    extended coefficient a in real space.
  """
  a_ext = extend_symmetrically_one_dim(a)
  an = a_ext.shape[0]

  # Set the frequency cutoff.
  n_large = 4 * n + 7

  # Construct Fourier coefficients of the bilinear nodal function.
  ind = np.minimum(np.arange(n_large), np.arange(n_large,0,-1)) * np.where(np.arange(n_large) > np.arange(n_large,0,-1), -1.0, 1.0)
  fact = np.zeros_like(ind, dtype=complex)
  fact[0] = 1.0
  fact[1:] = an * an * (1.0 / (np.pi * np.pi * ind[1:] * ind[1:])) * np.sin(np.pi * (ind[1:] / an)) * np.sin(np.pi * (ind[1:] / an))

  out_fft = fact

  # Multiply the nodal_fft by the transform of a.
  b = _backend_of(a)
  index = _signed_frequencies(n_large) % an
  a_transform = b.fft1(a_ext)[b.xp.asarray(index)]
  out_fft = _to_backend(b, out_fft) * a_transform

  # Extend the fft to a grid large enough for the product, with small prime factors.
  out_fft = extend_fft_one_dim(out_fft, _next_fast_size(n_large))

  # Return a in real space.
  return b.ifft1(out_fft)
  
if __name__ == '__main__':
  s = np.array([1,2,3,4,5])
  a = np.ones((10, 10))
  f = np.zeros((5, 5))
  print(single_side_dirichlet_neumann_map(s, a, f))
