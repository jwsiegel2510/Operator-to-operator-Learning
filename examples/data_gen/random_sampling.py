# Author: Jonathan Siegel
#
# Generates random diffusion coefficients and RHS for the darcy equation and for the Calderon problem.

from functools import lru_cache

import numpy as np

def sample_gaussian_field(n, m, width=0.1, variance=1.0, *, seed=None):
  """Samples from a Gaussian random field on a regular grid.

  args:
    n, m: dimensions of the output
    width: the width of the random field

  returns:
    sample from the Gaussian field.
  """
  _, _, samples = sample_gaussian_gp_fft(
      n, m, dx=1.0 / n, dy=1.0 / m, length_scale=(width, width), variance=variance, seed=seed)
  return samples[0,:,:]

def _next_power_of_two(n):
    return 1 if n <= 1 else 1 << (n - 1).bit_length()

def sample_scalar_diffusion(n, m, width_smooth=0.2, width_rough=0.025, variance=0.5,
                            spread=3.0, *, distribution="discontinuous", seed=None):
  """Sample a positive lognormal field or switch between two such fields.

  width_smooth and variance describe the zero-mean Gaussian fields before
  exponentiation. Only the discontinuous case uses the switching field
  (width_rough) and the two log offsets (+/- spread).
  """
  rng = np.random.default_rng(seed)
  if distribution == "smooth":
    return np.exp(sample_gaussian_field(n, m, width=width_smooth, variance=variance, seed=rng))
  if distribution != "discontinuous":
    raise ValueError("distribution must be smooth or discontinuous")

  _, _, smooth = sample_gaussian_gp_fft(
      n, m, dx=1.0 / n, dy=1.0 / m, length_scale=(width_smooth, width_smooth),
      variance=variance, n_samples=2, seed=rng)
  a_1, a_2 = smooth
  a_choice = sample_gaussian_field(n, m, width=width_rough, variance=1.0, seed=rng)
  return np.where(a_choice >= 0, np.exp(a_1 - spread), np.exp(a_2 + spread))

def sample_tensor_diffusion(n, m, *, width_smooth=0.2, width_rough=0.025, variance=0.5,
                            spread=3.0, distribution="discontinuous", seed=None):
  """Sample symmetric positive definite diffusion, ordered (a11, a22, a12)."""
  rng = np.random.default_rng(seed)
  params = dict(seed=rng, width_smooth=width_smooth, width_rough=width_rough, variance=variance,
                spread=spread, distribution=distribution)
  a11 = sample_scalar_diffusion(n, m, **params)
  a22 = sample_scalar_diffusion(n, m, **params)
  # Bound the correlation away from +/-1 to keep the determinant positive.
  correlation = 0.8 * np.tanh(sample_gaussian_field(n, m, width=width_smooth, seed=rng))
  return np.stack((a11, a22, correlation * np.sqrt(a11 * a22)))


def sample_piecewise_constant_scalar_diffusion(n, m, width=0.1, variance = 4.0):
  """Samples a random scalar diffusion field. The field jumps between two values depending on a Gaussian field.

  args:
    n, m: dimensions of the output
    width: the width of the random field
    variance: the large and small values

  returns:
    sample from the Gaussian field.
  """
  a_choice = sample_gaussian_field(n, m, width=width, variance = 1.0)
  return np.where(a_choice >= 0, np.exp(-1.0 * variance), np.exp(variance))


@lru_cache(maxsize=8)
def _covariance_sqrt_spectrum(nx, ny, dx, dy, ell_x, ell_y, variance, max_embedding_attempts):
    """Cache only the deterministic filter, independent of sample count and RNG."""
    # Embedding dimensions must be large enough that every displacement
    # within the requested grid appears without periodic wrap-around.
    mx = _next_power_of_two(max(1, 2 * (nx - 1)))
    my = _next_power_of_two(max(1, 2 * (ny - 1)))

    for _ in range(max_embedding_attempts):
        # Wrapped displacements on the embedding grid.
        ix = np.minimum(np.arange(mx), mx - np.arange(mx))
        iy = np.minimum(np.arange(my), my - np.arange(my))

        rx = dx * ix[:, None]
        ry = dy * iy[None, :]

        # First row/column of the block-circulant covariance matrix.
        covariance_lags = variance * np.exp(
            -0.5 * ((rx / ell_x) ** 2 + (ry / ell_y) ** 2)
        )

        # Eigenvalues of the circulant covariance matrix.
        eigenvalues = np.fft.fft2(covariance_lags).real

        scale = max(np.max(eigenvalues), 1.0)
        tolerance = 1e-12 * scale

        if np.min(eigenvalues) >= -tolerance:
            spectrum = np.maximum(eigenvalues, 0.0)
            np.sqrt(spectrum, out=spectrum)
            spectrum.flags.writeable = False
            return spectrum

        # A larger embedding often removes negative eigenvalues.
        mx *= 2
        my *= 2

    raise RuntimeError(
        "Could not find a positive-semidefinite circulant embedding. "
        "Try increasing max_embedding_attempts."
    )


def sample_gaussian_gp_fft(
    nx,
    ny,
    dx=1.0,
    dy=1.0,
    length_scale=(1.0, 1.0),
    variance=1.0,
    n_samples=1,
    seed=None,
    max_embedding_attempts=8,
):
    """
    Sample a zero-mean stationary Gaussian process on a 2D regular grid.

    The covariance kernel is

        k(r_x, r_y) = variance * exp(
            -0.5 * ((r_x / ell_x)**2 + (r_y / ell_y)**2)
        ).

    Circulant embedding and FFTs are used, so no dense covariance matrix
    or Cholesky factorization is required.

    Returns
    -------
    x : ndarray, shape (nx,)
        Coordinates along the first dimension.
    y : ndarray, shape (ny,)
        Coordinates along the second dimension.
    samples : ndarray, shape (n_samples, nx, ny)
        GP samples evaluated on the regular grid.
    """
    if nx < 1 or ny < 1:
        raise ValueError("nx and ny must be positive.")
    if variance < 0:
        raise ValueError("variance must be nonnegative.")

    ell_x, ell_y = length_scale
    if ell_x <= 0 or ell_y <= 0:
        raise ValueError("Length scales must be positive.")

    sqrt_spectrum = _covariance_sqrt_spectrum(
        nx, ny, dx, dy, ell_x, ell_y, variance, max_embedding_attempts)
    mx, my = sqrt_spectrum.shape
    rng = np.random.default_rng(seed)

    # Filtering real white noise by sqrt of the covariance spectrum produces
    # real GP samples with the requested covariance.
    white_noise = rng.standard_normal((n_samples, mx, my))

    spectrum = np.fft.fft2(white_noise, axes=(-2, -1))
    del white_noise
    spectrum *= sqrt_spectrum

    embedded_samples = np.fft.ifft2(
        spectrum,
        axes=(-2, -1),
    ).real

    # A view would keep the full complex embedding alive for each sample.
    samples = embedded_samples[:, :nx, :ny].copy()

    x = dx * np.arange(nx)
    y = dy * np.arange(ny)

    return x, y, samples

if __name__ == '__main__':
  n, m = (10, 10)
  u = sample_gaussian_field(n, m)
  print(u)
