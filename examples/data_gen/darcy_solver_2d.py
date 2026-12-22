# Author: Jonathan Siegel
#
# Implements solvers for the 2d darcy problem with tensor diffusion coefficient.
#
# Linear algebra runs on the CPU with NumPy and SciPy (whose FFTs are threaded),
# or on a GPU with CuPy. Pass device="cpu" to force the CPU, device="cuda" to
# require a GPU, or leave device=None to use a GPU when one is available.

import numpy as np
import scipy.fft as _scipy_fft
from functools import lru_cache
from math import sqrt

_CUPY = None

def _cupy():
  """The cupy module if it imports and a CUDA device is present, otherwise None."""
  global _CUPY
  if _CUPY is None:
    try:
      import cupy
      _CUPY = cupy if cupy.cuda.runtime.getDeviceCount() > 0 else False
    except Exception:
      _CUPY = False
  return _CUPY or None

def gpu_available():
  """True when CuPy is installed and at least one CUDA device is visible."""
  return _cupy() is not None

class _Backend:
  """NumPy/SciPy on the CPU, or CuPy on a GPU.

  Only FFTs, allocations, reductions and a few elementwise helpers differ, so
  the numerical code is shared.  NumPy's FFT is single threaded; SciPy's
  accepts workers, which is where the CPU speedup comes from.
  """

  def __init__(self, gpu=False, workers=-1):
    self.gpu = bool(gpu)
    self.xp = _cupy() if self.gpu else np
    if self.gpu and self.xp is None:
      raise RuntimeError("A GPU was requested but CuPy or a CUDA device is not available")
    self.workers = workers

  @property
  def device_id(self):
    """Separate CPU and per-CUDA-device entries in the multiplier caches."""
    return self.xp.cuda.runtime.getDevice() if self.gpu else None

  # -- allocation -----------------------------------------------------------
  def asarray(self, a):
    if self.gpu:
      return self.xp.asarray(a, dtype=self.xp.float64)
    return np.asarray(a, dtype=np.float64)

  def zeros(self, shape, dtype=None):
    return self.xp.zeros(shape, dtype=dtype)

  def zeros_like(self, a):
    return self.xp.zeros_like(a)

  def complex_zeros(self, shape):
    return self.xp.zeros(shape, dtype=self.xp.complex128)

  # -- elementwise and reductions -------------------------------------------
  def mean(self, a):
    return a.mean()

  def flip(self, a, axis):
    return self.xp.flip(a, axis)

  def meshgrid(self, x, y):
    return self.xp.meshgrid(x, y, indexing='ij')

  def gather(self, a, row, column):
    """a[np.ix_(row, column)] with the index arrays moved to the device."""
    i = self.xp.asarray(row)
    j = self.xp.asarray(column)
    return a[i[:, None], j[None, :]]

  # -- transforms -----------------------------------------------------------
  def fft(self, a):
    if self.gpu:
      return self.xp.fft.fft2(a, norm='forward')
    return _scipy_fft.fft2(a, norm='forward', workers=self.workers)

  def ifft(self, a, *, overwrite=False):
    if self.gpu:
      return self.xp.fft.ifft2(a, norm='forward').real
    return _scipy_fft.ifft2(a, norm='forward', workers=self.workers, overwrite_x=overwrite).real

  def fft1(self, a):
    if self.gpu:
      return self.xp.fft.fft(a, norm='forward')
    return _scipy_fft.fft(a, norm='forward', workers=self.workers)

  def ifft1(self, a):
    if self.gpu:
      return self.xp.fft.ifft(a, norm='forward').real
    return _scipy_fft.ifft(a, norm='forward', workers=self.workers).real

def _to_backend(b, a):
  """Move a plain NumPy constant onto the backend's device."""
  return a if not b.gpu else b.xp.asarray(a)

def _resolve(device):
  """device: None uses a GPU when one is available, "cpu" forces the CPU."""
  if device is None:
    return _Backend(gpu=gpu_available())
  if isinstance(device, str):
    if device.lower() in ("cpu", "numpy"):
      return _Backend(gpu=False)
    if device.lower() in ("cuda", "gpu", "cupy"):
      return _Backend(gpu=True)
    raise ValueError('device must be None, "cpu" or "cuda"')
  raise ValueError('device must be None, "cpu" or "cuda"')

def _backend_of(a):
  """The backend matching an existing array, without moving it."""
  return _Backend(gpu=(_cupy() is not None and type(a).__module__.split('.')[0] == 'cupy'))

def uniform_grid_solver_scalar(a, f, verbose=False, tol=10e-6, maxiter=None, device=None):
  """Solves the Darcy equation with scalar diffusion a and forcing term f with zero boundary conditions.
     The inputs a and f are assumed to be given on a uniform grid on the square. f is taken to be a 
     trigonometric sin polynomial given by its values at a uniform grid, and a is given by its values
     on a (potentially different) uniform grid via piecewise bilinear interpolation.

  args:
    a: scalar diffusion coefficient
    f: forcing term
    verbose: print per-iteration conjugate gradient diagnostics
    tol: relative tolerance on the RMS of the preconditioned residual
    maxiter: conjugate gradient iteration limit
    device: None uses a GPU when one is available, "cpu" forces the CPU, "cuda" requires a GPU

  returns:
    the solution (given on a grid of the same dimensions as f).
  """
  return uniform_grid_solver_tensor(a, None, a, f, tol, verbose=verbose, maxiter=maxiter,
                                    scalar_diffusion=True, device=device)

def uniform_grid_solver_tensor(a11, a12, a22, f, tol=10e-6, verbose=False, maxiter=None,
                               scalar_diffusion=False, device=None):
  """Solves the Darcy equation with tensor diffusion a and forcing term f with zero boundary conditions.
     The inputs a and f are assumed to be given on a uniform grid on the square. f is taken to be a 
     trigonometric sin polynomial given by its values at a uniform grid, and a is given by its values
     on a (potentially different) uniform grid via piecewise bilinear interpolation.

  args:
    a11, a12, a22: tensor diffusion coefficient; a12=None denotes no cross diffusion
    f: forcing term
    tol: relative tolerance on the RMS of the preconditioned residual, measured
         against its initial value, so that the result does not depend on the
         scaling of f
    verbose: print per-iteration conjugate gradient diagnostics
    maxiter: conjugate gradient iteration limit; defaults to 10*n*m capped at 10000
    scalar_diffusion: indicates whether the diagonal entries of the matrix are equal.
    device: None uses a GPU when one is available, "cpu" forces the CPU, "cuda" requires a GPU

  returns:
    the solution (given on a grid of the same dimensions as f).

  raises:
    ValueError: if an input is nonfinite, has an unexpected shape, or the
      diffusion tensor is not positive definite
    RuntimeError: if conjugate gradient breaks down or does not reach the tolerance
  """
  b = _resolve(device)
  arrays = [a11, a12, a22, f]
  arrays = [None if a is None else b.asarray(a) for a in arrays]
  a11, a12, a22, f = arrays
  # Preprocess the diffusion coefficients a. Calculate their projections onto a large enough trigonometric
  # polynomial space and extend to a large enough grid to allow multiplication by elements of the Galerkin space.
  if f.ndim != 2 or min(f.shape) < 1:
    raise ValueError("f must be a nonempty 2D interior grid")
  n, m = f.shape
  if tuple(a11.shape) != tuple(a22.shape) or (a12 is not None and tuple(a12.shape) != tuple(a11.shape)):
    raise ValueError("Coefficient arrays must share a single 2D shape")
  for name, a in (("a11", a11), ("a12", a12), ("a22", a22), ("f", f)):
    if a is not None and not bool(b.xp.isfinite(a).all()):
      raise ValueError(f"{name} must be finite")
  if bool((a11 <= 0).any()) or bool((a22 <= 0).any()):
    raise ValueError("The diagonal of the diffusion tensor must be positive")
  if a12 is not None and bool((a11 * a22 - a12 * a12 <= 0).any()):
    raise ValueError("The diffusion tensor must be positive definite")
  if not np.isfinite(tol) or tol <= 0:
    raise ValueError("tol must be a positive finite number")
  if maxiter is None:
    maxiter = min(10*n*m, 10000)
  a11 = extend_coefficients(a11, n, m)
  if a12 is not None:
    a12 = extend_coefficients(a12, n, m, off_diag = True)
  if scalar_diffusion:
    a22 = a11
  else:
    a22 = extend_coefficients(a22, n, m)

  # Apply square root laplace preconditioner to f.
  f = apply_inverse_square_root_laplace(f)

  # Implement CG on the preconditioned operator.
  u = b.zeros_like(f)
  r = f
  p = r
  rr = float(b.mean(r * r))
  target = tol * sqrt(rr)
  iter = 1
  residual = sqrt(rr)
  while (residual > target and iter <= maxiter):
    Ap = apply_preconditioned_operator(a11, a12, a22, p)
    denominator = float(b.mean(p * Ap))
    if not np.isfinite(denominator) or denominator <= 0:
      raise RuntimeError("CG breakdown: nonfinite residual or nonpositive curvature")
    alpha = rr / denominator
    u = u + alpha * p
    r_new = r - alpha * Ap
    rr_new = float(b.mean(r_new * r_new))
    if not np.isfinite(rr_new):
      raise RuntimeError("CG residual became nonfinite")
    if verbose:
      Ar = apply_preconditioned_operator(a11, a12, a22, r)
      print(iter)
      print(float(b.mean(p * Ar)), float(b.mean(r * Ap)))
      print(denominator)
    r = r_new
    p = r + (rr_new / rr) * p
    rr = rr_new
    residual = sqrt(rr)
    iter = iter + 1
  if residual > target:
    raise RuntimeError(f"CG did not converge in {maxiter} iterations (preconditioned residual RMS={residual:.3e}, target={target:.3e})")

  # Apply square root laplace preconditioner to the solution.
  return apply_inverse_square_root_laplace(u)

def _uniform_grid_solver_scalar_batch(a, f, tol=10e-6, maxiter=None, device=None):
  """Solves the scalar Darcy equation for a batch of right hand sides sharing a.

  args:
    a: scalar diffusion coefficient on a uniform grid
    f: forcing terms, with trailing interior shape (n, m) and leading batch dimensions
    tol: relative tolerance on the RMS of the preconditioned residual
    maxiter: conjugate gradient iteration limit; defaults to 10*n*m capped at 10000
    device: None uses a GPU when one is available, "cpu" forces the CPU, "cuda" requires a GPU

  returns:
    solutions with the same shape as f
  """
  return _uniform_grid_solver_tensor_batch(a, None, a, f, tol, maxiter, device)


def _uniform_grid_solver_tensor_batch(a11, a12, a22, f, tol=10e-6, maxiter=None, device=None):
  """Batched CG for a shared symmetric tensor, with scalar diffusion as a special case."""
  b = _resolve(device)
  f = b.asarray(f)
  if f.ndim < 2 or min(f.shape[-2:]) < 1:
    raise ValueError("f must have a nonempty 2D interior grid")
  n, m = f.shape[-2:]
  scalar = a11 is a22 and a12 is None
  a11 = b.asarray(a11)
  a22 = a11 if scalar else b.asarray(a22)
  a12 = None if a12 is None else b.asarray(a12)
  for entry in (a11, a22, a12):
    if entry is not None and (entry.ndim != 2 or entry.shape != a11.shape
                              or not bool(b.xp.isfinite(entry).all())):
      raise ValueError("Coefficient entries must be finite and share one 2D shape")
  if bool((a11 <= 0).any()) or bool((a22 <= 0).any()) or (
      a12 is not None and bool((a11 * a22 <= a12 * a12).any())):
    raise ValueError("The diffusion tensor must be positive definite")
  if not np.isfinite(tol) or tol <= 0:
    raise ValueError("tol must be a positive finite number")
  if maxiter is None:
    maxiter = min(10*n*m, 10000)
  a11 = extend_coefficients(a11, n, m)
  a22 = a11 if scalar else extend_coefficients(a22, n, m)
  if a12 is not None:
    a12 = extend_coefficients(a12, n, m, off_diag=True)

  # Apply square root laplace preconditioner to f.
  rhs = apply_inverse_square_root_laplace(f)
  u = b.zeros_like(rhs)
  r = rhs
  p = rhs
  axes = (-2, -1)
  rr = b.xp.mean(r * r, axis=axes)
  target = tol * b.xp.sqrt(rr)
  residual = b.xp.sqrt(rr)
  active = residual > target
  iter = 1
  while bool(b.xp.any(active)) and iter <= maxiter:
    Ap = apply_preconditioned_operator(a11, a12, a22, p)
    denominator = b.xp.mean(p * Ap, axis=axes)
    bad = active & (~b.xp.isfinite(denominator) | (denominator <= 0))
    if bool(b.xp.any(bad)):
      raise RuntimeError("CG breakdown: nonfinite residual or nonpositive curvature")
    safe_denominator = b.xp.where(active, denominator, 1.0)
    alpha = b.xp.where(active, rr / safe_denominator, 0.0)
    u += alpha[..., None, None] * p
    r_new = r - alpha[..., None, None] * Ap
    rr_new = b.xp.mean(r_new * r_new, axis=axes)
    if bool(b.xp.any(active & (~b.xp.isfinite(rr_new)))):
      raise RuntimeError("CG residual became nonfinite")
    beta = b.xp.where(active, rr_new / b.xp.where(rr == 0, 1.0, rr), 0.0)
    p = b.xp.where(active[..., None, None], r_new + beta[..., None, None] * p, 0.0)
    r = r_new
    rr = rr_new
    residual = b.xp.sqrt(rr)
    active = residual > target
    iter += 1
  if bool(b.xp.any(residual > target)):
    raise RuntimeError(f"CG did not converge in {maxiter} iterations (preconditioned residual RMS={float(b.xp.max(residual)):.3e}, target={float(b.xp.max(target)):.3e})")

  # Apply square root laplace preconditioner to the solution.
  return apply_inverse_square_root_laplace(u)

def _next_power_of_two(n):
    return 1 if n <= 1 else 1 << (n - 1).bit_length()

@lru_cache(maxsize=128)
def _next_fast_size(n):
    """Smallest 5-smooth integer (2^a 3^b 5^c) at least n.

    The padded grid only has to exceed 4n+6, so rounding it up to a power of two
    almost doubles it. At n = 255 that is 2048 instead of 1080: four times the
    memory and seven times the transform time for the same answer.
    """
    if n <= 1:
        return 1
    best = None
    power_of_two = 1
    while power_of_two < n:
        power_of_three = power_of_two
        while power_of_three < n:
            candidate = power_of_three
            while candidate < n:
                candidate *= 5
            if best is None or candidate < best:
                best = candidate
            power_of_three *= 3
        power_of_two *= 2
    return best

def _signed_frequencies(n):
    """Integer frequencies in FFT order: 0, 1, ..., -2, -1."""
    k = np.arange(n)
    return np.where(k <= (n - 1) // 2, k, k - n)

def _grid_constant(values, device_id):
  """Keep cached multipliers on their target device, read-only on CPU."""
  if device_id is None:
    values.flags.writeable = False
    return values
  cp = _cupy()
  with cp.cuda.Device(device_id):
    return cp.asarray(values)

@lru_cache(maxsize=32)
def _derivative_factors(size, device_id):
  # Preserve the positive Nyquist frequency for even padded grids.
  k = np.arange(size)
  return _grid_constant(1j * np.pi * np.where(k <= size // 2, k, k - size), device_id)

@lru_cache(maxsize=8)
def _laplace_scaling(n, m, device_id):
  """Denominators for the nonzero sine modes of the inverse square root."""
  x = np.arange(1, 2*n + 2)
  y = np.arange(1, 2*m + 2)
  x = np.minimum(x, 2*n + 2 - x)
  y = np.minimum(y, 2*m + 2 - y)
  return _grid_constant(np.pi * np.sqrt(x[:, None]**2 + y[None, :]**2), device_id)

def apply_preconditioned_operator(a11, a12, a22, u):
  """Applies the Darcy operator, symmetrically preconditioned by the Laplacian. The coefficients a are
     assumed to already be extended to a large enough grid by the function extend_coefficients below.
     Leading dimensions of u are independent right hand sides sharing the same coefficients.

  args:
    a11, a12, a22: tensor diffusion coefficient, already extended; a12=None means no cross term
    u: iterate (a single 2-D array or a batch with trailing shape (n, m))

  returns:
    next iterate
  """
  b = _backend_of(u)
  n, m = u.shape[-2:]

  # Only private FFT temporaries are overwritten. The inputs and the
  # broadcast derivative factors are shared across CG iterations.
  large_n = _next_fast_size(4*n + 7)
  large_m = _next_fast_size(4*m + 7)
  device_id = b.device_id
  factx = _derivative_factors(large_n, device_id)[:, None]
  facty = _derivative_factors(large_m, device_id)[None, :]

  extended = extend_antisymmetrically(apply_inverse_square_root_laplace(u))
  fft_u1 = extend_fft(b.fft(extended), large_n, large_m)
  del extended
  grad_x = b.ifft(fft_u1 * factx, overwrite=True)
  fft_u1 *= facty
  grad_y = b.ifft(fft_u1, overwrite=True)
  del fft_u1

  # With no cross term each gradient can hold its own flux.
  if a12 is None:
    grad_x *= a11
    grad_y *= a22
  else:
    grad_x, grad_y = (a11 * grad_x + a12 * grad_y,
                      a12 * grad_x + a22 * grad_y)

  flux_x = b.fft(grad_x)
  del grad_x
  flux_y = b.fft(grad_y)
  del grad_y

  # Form the negative divergence only in the four retained Fourier blocks.
  # This avoids allocating a full padded divergence spectrum.
  out_fft = b.complex_zeros(u.shape[:-2] + (2*n+2, 2*m+2))
  for x in _mode_slices(2*n+2):
    for y in _mode_slices(2*m+2):
      out_fft[..., x, y] -= (flux_x[..., x, y] * factx[x, :] +
                             flux_y[..., x, y] * facty[:, y])
  del flux_x, flux_y

  # Project onto the sin space (of antisymmetric functions on the larger grid).
  extended_out_u = b.ifft(out_fft, overwrite=True)
  pp = extended_out_u[..., 1:n+1, 1:m+1]
  nn = b.flip(b.flip(extended_out_u[..., n+2:, m+2:], -2), -1)
  pn = b.flip(extended_out_u[..., 1:n+1, m+2:], -1)
  npart = b.flip(extended_out_u[..., n+2:, 1:m+1], -2)
  out_u = 0.25 * (pp + nn - pn - npart)

  # Apply other half of Laplace preconditioner.
  return apply_inverse_square_root_laplace(out_u)

def extend_coefficients(a, n, m, off_diag = False):
  """Given input coefficients which are piecewise bilinear on a given grid, calculates the
     projection of these coefficients onto a large enough trigonometric polynomial space
     to ensure that the corresponding bilinear form is preserved on the sin Galerkin space.
     Then, extends this to a large enough grid to enable correct multiplication with an
     element of the sin Galerkin space. Off diagonal entries must be handled differently,
     namely they must be extended antisymmetrically.

  args:
    a: input
    n, m: size of the solution grid.

  returns:
    extended coefficient a in real space.
  """
  b = _backend_of(a)
  a_ext = extend_symmetrically(a)
  if off_diag:
    a_ext = extend_antisymmetrically(a[1:-1,1:-1])
  a_n, a_m = a_ext.shape

  # Set the frequency cutoff. This is large enough to ensure exact multiplication by a product of Galerkin functions.
  n_large = 4 * n + 7
  m_large = 4 * m + 7

  # Construct Fourier coefficients of the bilinear nodal function.
  def indices(N):
    i = np.minimum(np.arange(N), np.arange(N,0,-1))
    return i * np.where(np.arange(N) > np.arange(N,0,-1), -1.0, 1.0)
  x_ind, y_ind = indices(n_large), indices(m_large)

  def hat(ind, size):
    out = np.zeros_like(ind, dtype=complex)
    out[0] = 1.0
    out[1:] = size * size * (1.0 / (np.pi * np.pi * ind[1:] * ind[1:])) * np.sin(np.pi * (ind[1:] / size)) * np.sin(np.pi * (ind[1:] / size))
    return out

  x_fact, y_fact = hat(x_ind, a_n), hat(y_ind, a_m)

  # For the off diagonal entries the boundary values must be handled specially in order to ensure precise antisymmetry.
  if off_diag:
    horizontal_ext = b.zeros_like(a_ext)
    horizontal_ext[0,1:a_m // 2] = a[0,1:-1]
    horizontal_ext[0,a_m // 2 + 1:] = -1.0 * a[0,-2:0:-1]
    horizontal_ext[a_n // 2, 1:a_m // 2] = -1.0 * a[-1,1:-1]
    horizontal_ext[a_n // 2, a_m // 2 + 1:] = 1.0 * a[-1,-2:0:-1]

    vertical_ext = b.zeros_like(a_ext)
    vertical_ext[1:a_n // 2, 0] = a[1:-1,0]
    vertical_ext[a_n // 2 + 1:, 0] = -1.0 * a[-2:0:-1,0]
    vertical_ext[1:a_n // 2, a_m // 2] = -1.0 * a[1:-1,-1]
    vertical_ext[a_n // 2 + 1:, a_m // 2] = 1.0 * a[-2:0:-1,-1]

    corner_ext = b.zeros_like(a_ext)
    corner_ext[0,0] = a[0,0]
    corner_ext[0, a_m // 2] = -1.0 * a[0, -1]
    corner_ext[a_n // 2, 0] = -1.0 * a[-1,0]
    corner_ext[a_n // 2, a_m // 2] = a[-1,-1]

    x_boundary = np.zeros_like(x_ind, dtype=complex)
    x_boundary[1:] = a_n * a_n * (0.5j / (np.pi * np.pi * x_ind[1:] * x_ind[1:])) * np.sin(2.0 * np.pi * (x_ind[1:] / a_n)) - 1.0j * a_n / (np.pi * x_ind[1:])

    y_boundary = np.zeros_like(y_ind, dtype=complex)
    y_boundary[1:] = a_m * a_m * (0.5j / (np.pi * np.pi * y_ind[1:] * y_ind[1:])) * np.sin(2.0 * np.pi * (y_ind[1:] / a_m)) - 1.0j * a_m / (np.pi * y_ind[1:])

    x_horiz, y_horiz = b.meshgrid(_to_backend(b, x_boundary), _to_backend(b, y_fact))
    horiz_fft = x_horiz * y_horiz
    x_vert, y_vert = b.meshgrid(_to_backend(b, x_fact), _to_backend(b, y_boundary))
    vert_fft = x_vert * y_vert
    x_corner, y_corner = b.meshgrid(_to_backend(b, x_boundary), _to_backend(b, y_boundary))
    corner_fft = x_corner * y_corner

    horiz_transform = b.fft(horizontal_ext)
    vert_transform = b.fft(vertical_ext)
    corner_transform = b.fft(corner_ext)

  x_comp, y_comp = b.meshgrid(_to_backend(b, x_fact), _to_backend(b, y_fact))
  out_fft = x_comp * y_comp

  # Multiply the nodal_fft by the transform of a. Each output frequency takes the
  # coefficient spectrum at the same signed frequency reduced modulo the coefficient
  # grid, so the whole multiplication is one gather rather than a nested loop over
  # frequencies. This relies on n_large and m_large being odd, which 4*n+7 and 4*m+7
  # always are: for an even size the Nyquist index would be reached from both sides.
  row = _signed_frequencies(n_large) % a_n
  column = _signed_frequencies(m_large) % a_m

  out_fft = out_fft * b.gather(b.fft(a_ext), row, column)
  if off_diag:
    out_fft = out_fft + horiz_fft * b.gather(horiz_transform, row, column)
    out_fft = out_fft + vert_fft * b.gather(vert_transform, row, column)
    out_fft = out_fft + corner_fft * b.gather(corner_transform, row, column)

  # Extend the fft to a grid large enough for the product, with small prime factors.
  out_fft = extend_fft(out_fft, _next_fast_size(n_large), _next_fast_size(m_large))

  # Return a in real space.
  return b.ifft(out_fft)

def extend_symmetrically(a):
  """Extends the input symmetrically and periodically.

  args:
    a: input

  returns:
    extended input
  """
  b = _backend_of(a)
  n, m = a.shape
  extended_a = b.zeros((2*n - 2, 2*m - 2))
  extended_a[0:n, 0:m] = a
  extended_a[0:n, m:2*m - 2] = a[:, -2:0:-1]
  extended_a[n:2*n-2, 0:m] = a[-2:0:-1, :]
  extended_a[n:2*n-2, m:2*m - 2] = a[-2:0:-1, -2:0:-1]

  return extended_a

def extend_antisymmetrically(u):
  """Extends the input antisymmetrically periodically with zero boundary conditions.

  args:
    u: input, with trailing shape (n, m); leading dimensions are batched

  returns:
    extended input
  """
  b = _backend_of(u)
  n, m = u.shape[-2:]
  extended_u = b.zeros(u.shape[:-2] + (2*n+2, 2*m+2))
  extended_u[..., 1:n+1, 1:m+1] = u
  extended_u[..., n+2:2*n+2, 1:m+1] = -1.0 * u[..., ::-1 ,:]
  extended_u[..., 1:n+1, m+2:2*m+2] = -1.0 * u[..., :, ::-1]
  extended_u[..., n+2:2*n+2, m+2:2*m+2] = u[..., ::-1, ::-1]

  return extended_u

def extend_fft(u_fft, n, m):
  """Given the Fourier transform of a function u, extends this to a larger grid with sizes n x m.
     If n or m are even, we must take care to split the half frequencies into positive and negative parts.
     Leading dimensions of u_fft are batched.

  args:
    u_fft: input Fourier transform
    n, m: dimensions of the larger grid, should both be at least as large as the dimensions of u

  returns:
    extended Fourier transform on a grid of size n x m
  """
  b = _backend_of(u_fft)
  extended_fft = b.complex_zeros(u_fft.shape[:-2] + (n, m))
  n_u, m_u = u_fft.shape[-2:]

  # Determine largest odd numbers less than n_u and m_u.
  n_odd = 2 * ((n_u-1)//2) + 1
  m_odd = 2 * ((m_u-1)//2) + 1

  # Fill in all of the Fourier modes except the potential middle frequency.
  extended_fft[..., 0:n_odd // 2 + 1, 0:m_odd // 2 + 1] += u_fft[..., 0:n_odd // 2 + 1, 0:m_odd // 2 + 1]
  extended_fft[..., 0:n_odd // 2 + 1, :-(m_odd // 2)-1:-1] += u_fft[..., 0:n_odd // 2 + 1, :-(m_odd // 2)-1:-1]
  extended_fft[..., :-(n_odd // 2)-1:-1, 0:m_odd // 2 + 1] += u_fft[..., :-(n_odd // 2)-1:-1, 0:m_odd // 2 + 1]
  extended_fft[..., :-(n_odd // 2)-1:-1, :-(m_odd // 2)-1:-1] += u_fft[..., :-(n_odd // 2)-1:-1, :-(m_odd // 2)-1:-1]

  # Fill in the remaining frequencies. Half frequencies must be split between positive and negative pieces.
  if n_u % 2 == 0:
    extended_fft[..., n_u // 2, 0:m_odd // 2 + 1] += 0.5 * u_fft[..., n_u // 2, 0:m_odd // 2 + 1]
    extended_fft[..., -(n_u // 2), 0:m_odd // 2 + 1] += 0.5 * u_fft[..., n_u // 2, 0:m_odd // 2 + 1]

  if m_u % 2 == 0:
    extended_fft[..., 0:n_odd // 2 + 1, m_u // 2] += 0.5 * u_fft[..., 0:n_odd // 2 + 1, m_u // 2]
    extended_fft[..., 0:n_odd // 2 + 1, -(m_u // 2)] = 0.5 * u_fft[..., 0:n_odd // 2 + 1, m_u // 2]

  if (n_u % 2 == 0) and (m_u//2 == 0):
    extended_fft[..., n_u // 2, m_u // 2] += 0.25 * u_fft[..., n_u // 2, m_u // 2]
    extended_fft[..., -(n_u // 2), m_u // 2] += 0.25 * u_fft[..., n_u // 2, m_u // 2]
    extended_fft[..., n_u // 2, -(m_u // 2)] += 0.25 * u_fft[..., n_u // 2, m_u // 2]
    extended_fft[..., -(n_u // 2), -(m_u // 2)] += 0.25 * u_fft[..., n_u // 2, m_u // 2]

  return extended_fft

def _mode_slices(size):
  """For even sizes both signs of the Nyquist mode contribute to one slot."""
  half = size // 2
  return (slice(0, half + 1), slice(-half, None)) if half else (slice(0, 1),)

def project_fft(u_fft, n, m):
  """Projects the Fourier transform of a function u onto the space spanned by n x m Fourier frequencies.
     Leading dimensions of u_fft are batched.

  args:
    u_fft: input Fourier transform
    n, m: dimensions of the projected grid, should both be at most as large as the dimensions of u

  returns:
    Projected Fourier transform on a grid of size n x m.
  """
  b = _backend_of(u_fft)
  projected_fft = b.complex_zeros(u_fft.shape[:-2] + (n, m))
  for x in _mode_slices(n):
    for y in _mode_slices(m):
      projected_fft[..., x, y] += u_fft[..., x, y]
  return projected_fft

def apply_inverse_square_root_laplace(u):
  """Applies the inverse of the square root of the Laplacian with zero-boundary conditions on a uniform grid.
     Leading dimensions of u are independent right hand sides.

  args:
    u: input, with trailing shape (n, m)

  returns:
    square root of the inverse Laplace operator applied to u.
  """
  b = _backend_of(u)
  n, m = u.shape[-2:]

  # Extend u antisymmetrically using the zero boundary conditions.
  extended_grid = extend_antisymmetrically(u)
  
  # Evaluate the Fourier transform and apply the appropriate multiplier. Since the multiplier is symmetric
  # no extension to an odd grid is necessary.
  fourier_transform = b.fft(extended_grid)
  fourier_transform[..., 1:, 1:] /= _laplace_scaling(n, m, b.device_id)

  # Invert the Fourier transform and extract the function.
  inverse_transform = b.ifft(fourier_transform, overwrite=True)
  return inverse_transform[..., 1:n+1, 1:m+1]

if __name__ == '__main__':
  n, m = (512, 512)
  f = np.ones((n, m))
  a = np.ones((3*n, 3*m))
  a[n:2*n, m:2*m] = 100
  u = uniform_grid_solver_scalar(a, f)
