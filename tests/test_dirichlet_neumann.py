# Tests for the single-side Dirichlet-Neumann map.
#
# The exact conormal DtN map on the bottom side of the unit square has a closed
# form when a is constant: for -div(a grad u) = 0 with u(x,0) = g(x) and u = 0
# on the other three sides, the conormal derivative -a du/dy at y = 0 is
# sum_k a k pi coth(k pi) g_k sin(k pi x), so the map is diagonal in the sine
# basis with entries a k pi coth(k pi).
#
# Two other structures are exact for any positive definite a: the map is
# self-adjoint and positive definite, since <g, Dg> is the Dirichlet energy
# a|grad u|^2. The tests below check those, the analytic symbol, and the
# intermediate quantities, which is what localises a fault when one appears.
#
# Accuracy note: the map is computed weakly as the Galerkin energy pairing, so
# its error is the squared energy error of the harmonic extension. For constant
# a the diagonal converges at third order in n for a fixed mode k. Tolerances
# below are kept loose, especially for the higher modes at small n.

import unittest
from unittest.mock import patch
import numpy as np
from examples.data_gen import dirichlet_neumann as dtn
from examples.data_gen import single_side_dirichlet_neumann_map
from examples.data_gen import single_side_dirichlet_neumann_matrix
from examples.data_gen.darcy_solver_2d import uniform_grid_solver_scalar, _uniform_grid_solver_scalar_batch
from examples.data_gen.dirichlet_neumann import prepare_darcy_rhs

def interior_grid(n):
  x = np.arange(1, n + 1) / (n + 1)
  return np.meshgrid(x, x, indexing='ij')

def nodal_grid(n):
  return np.meshgrid(np.linspace(0.0, 1.0, n + 2), np.linspace(0.0, 1.0, n + 2), indexing='ij')

def sine_transform(n):
  """Exact sine coefficients from values at the interior nodes, for a sine polynomial."""
  x = np.arange(1, n + 1) / (n + 1)
  return (2.0 / (n + 1)) * np.sin(np.pi * np.outer(np.arange(1, n + 1), x))

def assemble_matrix(a, n):
  """D[i, j] is the sine coefficient i of the response to boundary mode j."""
  transform = sine_transform(n)
  x = np.arange(1, n + 1) / (n + 1)
  columns = []
  for j in range(n):
    g = np.sin((j + 1) * np.pi * x)
    columns.append(transform @ single_side_dirichlet_neumann_map(g, a, np.zeros((n, n))))
  return np.column_stack(columns)

def diagonal_entry(a, n, k):
  x = np.arange(1, n + 1) / (n + 1)
  g = np.sin(k * np.pi * x)
  return (sine_transform(n) @ single_side_dirichlet_neumann_map(g, a, np.zeros((n, n))))[k - 1]

def mode_basis_matrix(D, m):
  """Nodal-basis matrix D expressed in the sine coefficient basis."""
  T = sine_transform(m)
  return T @ D @ (0.5 * (m + 1) * T)

def composite_projection(values, n, points=16):
  """L2 projection of a function given as a callable, exact for the integrands here.

  The coefficient grid has kinks at the cell boundaries, so the quadrature is
  done cell by cell.
  """
  edges = np.arange(n + 2) / (n + 1)
  q, w = np.polynomial.legendre.leggauss(points)
  nodes, weights = [], []
  for a, b in zip(edges[:-1], edges[1:]):
    nodes.append(0.5 * (b - a) * q + 0.5 * (a + b))
    weights.append(0.5 * (b - a) * w)
  qx, wx = np.concatenate(nodes), np.concatenate(weights)
  QX, QY = np.meshgrid(qx, qx, indexing='ij')
  W = np.outer(wx, wx)
  S = np.sin(np.pi * np.outer(qx, np.arange(1, n + 1)))
  coefficients = 4.0 * (S.T @ (W * values(QX, QY)) @ S)
  N = np.sin(np.pi * np.outer(np.arange(1, n + 1) / (n + 1), np.arange(1, n + 1)))
  return N @ coefficients @ N.T

def vertical_reference(a, da, k, points=4001):
  """Exact DtN entry for a coefficient depending only on y.

  For a = a(y) the x modes decouple: u_k solves (a u_k')' - k^2 pi^2 a u_k = 0
  with u_k(0) = 1 and u_k(1) = 0, and the entry is -a(0) u_k'(0).  Solved here
  by finite differences on a fine grid, independently of the spectral code.
  """
  y = np.linspace(0.0, 1.0, points)
  h = y[1] - y[0]
  av, apv = a(y)[1:-1], da(y)[1:-1]
  lam = k**2 * np.pi**2
  m = points - 2
  lower = av / h**2 - apv / (2 * h)
  diag = -2 * av / h**2 - lam * av
  upper = av / h**2 + apv / (2 * h)
  rhs = np.zeros(m)
  rhs[0] = -lower[0]          # u(0) = 1
  # Thomas algorithm
  c = upper.copy()
  d = rhs.copy()
  b = diag.copy()
  a_lower = lower.copy()
  for i in range(1, m):
    w = a_lower[i] / b[i - 1]
    b[i] -= w * c[i - 1]
    d[i] -= w * d[i - 1]
  v = np.empty(m)
  v[-1] = d[-1] / b[-1]
  for i in range(m - 2, -1, -1):
    v[i] = (d[i] - c[i] * v[i + 1]) / b[i]
  u = np.concatenate(([1.0], v, [0.0]))
  du = (-3 * u[0] + 4 * u[1] - u[2]) / (2 * h)
  return -a(np.array([0.0]))[0] * du

class TestDirichletNeumannMap(unittest.TestCase):
  def test_constant_coefficient_matrix_is_diagonal_and_positive_definite(self):
    """For a = 1 the map is diagonal with entries k pi coth(k pi)."""
    n = 7
    D = assemble_matrix(np.ones((n + 2, n + 2)), n)
    self.assertLess(np.abs(D - D.T).max(), 1e-10)
    self.assertLess(np.abs(D - np.diag(np.diag(D))).max(), 1e-10)
    self.assertGreater(np.linalg.eigvalsh(D).min(), 0.0)
    for k in range(1, 3):
      exact = k * np.pi / np.tanh(k * np.pi)
      self.assertLess(abs(D[k - 1, k - 1] - exact) / exact, 0.2, f'k = {k}')
    # the first-order envelope degrades like k^2 / n, so higher modes are only
    # checked for being positive and increasing at this n
    diagonal = np.diag(D)
    self.assertTrue(np.all(np.diff(diagonal) > 0))

  def test_constant_coefficient_single_mode_is_within_the_first_order_envelope(self):
    """The k = 1 entry approaches pi coth(pi) and is within 5% by n = 31."""
    exact = np.pi / np.tanh(np.pi)
    coarse = diagonal_entry(np.ones((17, 17)), 15, 1)
    fine = diagonal_entry(np.ones((33, 33)), 31, 1)
    self.assertLess(abs(fine - exact) / exact, 0.05)
    self.assertLess(abs(fine - exact), abs(coarse - exact))

  def test_lifting_source_is_the_exact_projection(self):
    """prepare_darcy_rhs must return the projection of div(a grad((1-y) g)).

    This is the sharpest test of the coefficient multipliers: for a = 2 + 3y the
    source is -a(y)(1-y) pi^2 sin(pi x) - a'(y) sin(pi x), which no amount of
    tolerance tuning can fake.
    """
    n = 15
    x = np.arange(1, n + 1) / (n + 1)
    XN, YN = nodal_grid(n)
    g = np.sin(np.pi * x)
    source_a_y = lambda X, Y: -(2 + 3 * Y) * (1 - Y) * np.pi**2 * np.sin(np.pi * X) - 3 * np.sin(np.pi * X)
    source_a_xy = lambda X, Y: ((1 - Y) * np.pi * np.cos(np.pi * X)
                                + (2 + X + Y) * (1 - Y) * (-np.pi**2 * np.sin(np.pi * X))
                                - np.sin(np.pi * X))
    source_a_x = lambda X, Y: ((1 - Y) * np.pi * np.cos(np.pi * X)
                               + (2 + X) * (1 - Y) * (-np.pi**2 * np.sin(np.pi * X)))
    for label, values, a in [
        ('a = 2 + 3y', source_a_y, (2 + 3 * YN) * np.ones_like(XN)),
        ('a = 2 + x + y', source_a_xy, 2 + XN + YN),
        ('a = 2 + x', source_a_x, 2 + XN)]:
      expected = composite_projection(values, n)
      got = prepare_darcy_rhs(g, a)
      self.assertLess(np.abs(got - expected).max() / np.abs(expected).max(), 1e-8, label)

  def test_forcing_path_is_exact_inside_the_galerkin_space(self):
    """With zero boundary data, f = -div(a grad u) for u in V_n returns -a du/dy exactly."""
    n = 15
    X, Y = interior_grid(n)
    S = np.sin(np.pi * np.outer(np.arange(1, n + 1) / (n + 1), np.arange(1, n + 1)))
    rng = np.random.default_rng(0)
    coefficients = rng.standard_normal((n, n))
    k = np.arange(1, n + 1)
    f = np.pi**2 * (S @ ((k[:, None]**2 + k[None, :]**2) * coefficients) @ S.T)
    expected = -(S @ (coefficients @ (k * np.pi)))
    got = single_side_dirichlet_neumann_map(np.zeros(n), np.ones((n + 2, n + 2)), f)
    self.assertLess(np.abs(got - expected).max() / np.abs(expected).max(), 1e-8)

  def test_linearity_in_boundary_data_and_forcing(self):
    n = 7
    x = np.arange(1, n + 1) / (n + 1)
    g1, g2 = np.sin(np.pi * x), 0.4 * np.sin(2 * np.pi * x)
    X, Y = interior_grid(n)
    f1 = np.sin(np.pi * X) * np.sin(2 * np.pi * Y)
    f2 = 0.5 * np.ones((n, n))
    a = np.full((n + 2, n + 2), 2.0)
    combined = single_side_dirichlet_neumann_map(g1 + g2, a, f1 + f2)
    split = single_side_dirichlet_neumann_map(g1, a, f1) + single_side_dirichlet_neumann_map(g2, a, f2)
    self.assertLess(np.abs(combined - split).max() / np.abs(combined).max(), 1e-5)

  def test_two_dimensional_coefficient_keeps_the_map_self_adjoint(self):
    """A scalar diffusion gives a self-adjoint positive map whatever a is."""
    n = 7
    XN, YN = nodal_grid(n)
    for label, a in [
        ('a = 2 + 0.5 sin2pi x sin2pi y',
         2 + 0.5 * np.sin(2 * np.pi * XN) * np.sin(2 * np.pi * YN)),
        ('a = 1 + 3 y', 1 + 3 * YN)]:
      D = assemble_matrix(a, n)
      scale = np.abs(D).max()
      self.assertLess(np.abs(D - D.T).max() / scale, 5e-2, label)
      self.assertGreater(np.linalg.eigvalsh(D).min(), 0.0, label)

  def test_energy_is_positive(self):
    """<g, Dg> is the Dirichlet energy, positive for any admissible a."""
    n = 7
    XN, YN = nodal_grid(n)
    x = np.arange(1, n + 1) / (n + 1)
    g = np.sin(np.pi * x) + 0.3 * np.sin(3 * np.pi * x)
    for label, a in [
        ('constant', np.full((n + 2, n + 2), 2.0)),
        ('high contrast', np.where(np.sqrt((XN - 0.5)**2 + (YN - 0.5)**2) < 0.3, 1e3, 1.0))]:
      out = single_side_dirichlet_neumann_map(g, a, np.zeros((n, n)))
      self.assertGreater(0.5 * np.dot(g, sine_transform(n) @ out), 0.0, label)

  def test_vertical_coefficient_matches_an_independent_finite_difference_solve(self):
    """a = 2 + 3y: the x modes decouple, so the entry has a 1-D reference."""
    for k in [1, 2]:
      reference = vertical_reference(lambda y: 2 + 3 * y, lambda y: 3 + 0 * y, k)
      n = 31
      value = diagonal_entry((2 + 3 * nodal_grid(n)[1]) * np.ones((n + 2, n + 2)), n, k)
      self.assertLess(abs(value - reference) / reference, 0.05, f'k = {k}')

  def test_matrix_columns_are_map_applied_to_nodal_basis_vectors(self):
    """For m = n the columns are the map applied to the standard nodal basis."""
    n = 7
    XN, YN = nodal_grid(n)
    a = 2 + 0.5 * np.sin(2 * np.pi * XN) * np.sin(2 * np.pi * YN)
    D = single_side_dirichlet_neumann_matrix(n, n, a, device="cpu")
    self.assertEqual(D.shape, (n, n))
    columns = np.column_stack([
        single_side_dirichlet_neumann_map(np.eye(n)[:, j], a, np.zeros((n, n)), device="cpu")
        for j in range(n)])
    self.assertLess(np.abs(D - columns).max() / np.abs(columns).max(), 1e-10)

  def test_matrix_with_finer_solution_grid_uses_trigonometric_interpolation(self):
    """m = 5 boundary nodes solved on an n = 15 grid matches the interpolated map."""
    m, n = 5, 15
    XN, YN = nodal_grid(n)
    a = 2 + XN + 0.5 * np.sin(2 * np.pi * XN) * np.sin(2 * np.pi * YN)
    g = np.random.default_rng(3).standard_normal(m)
    Tm, Tn = sine_transform(m), sine_transform(n)
    coefficients = Tm @ g
    g_n = ((n + 1) / 2) * Tn[:, :m] @ coefficients
    flux_n = single_side_dirichlet_neumann_map(g_n, a, np.zeros((n, n)), device="cpu")
    flux_m = ((m + 1) / 2) * Tm @ (Tn @ flux_n)[:m]
    D = single_side_dirichlet_neumann_matrix(m, n, a, device="cpu")
    self.assertEqual(D.shape, (m, m))
    self.assertLess(np.abs(D @ g - flux_m).max() / np.abs(flux_m).max(), 1e-4)

  def test_matrix_constant_coefficient_is_diagonal_in_sine_basis(self):
    """For a = 1 the mode-basis matrix is diagonal with entries k pi coth(k pi)."""
    m, n = 7, 31
    D = single_side_dirichlet_neumann_matrix(m, n, np.ones((n + 2, n + 2)), device="cpu")
    M = mode_basis_matrix(D, m)
    self.assertLess(np.abs(M - np.diag(np.diag(M))).max(), 1e-8)
    for k in range(1, 4):
      exact = k * np.pi / np.tanh(k * np.pi)
      self.assertLess(abs(M[k - 1, k - 1] - exact) / exact, 1e-3, f'k = {k}')

  def test_matrix_is_self_adjoint_and_positive_definite(self):
    """In the sine basis the weak matrix is symmetric positive definite."""
    m, n = 7, 15
    XN, YN = nodal_grid(n)
    a = 2 + 0.5 * np.sin(2 * np.pi * XN) * np.sin(2 * np.pi * YN)
    D = single_side_dirichlet_neumann_matrix(m, n, a, device="cpu")
    M = mode_basis_matrix(D, m)
    self.assertLess(np.abs(M - M.T).max() / np.abs(M).max(), 1e-4)
    self.assertGreater(np.linalg.eigvalsh(M).min(), 0.0)

  def test_matrix_layered_coefficient_matches_the_exact_diagonal(self):
    """a = 1 below y = 1/2 and a = 100 above: the x modes decouple exactly."""
    m, n = 5, 31
    XN, YN = nodal_grid(n)
    y0, a1, a2 = 0.5, 1.0, 100.0
    a = np.where(YN < y0, a1, a2)
    D = single_side_dirichlet_neumann_matrix(m, n, a, device="cpu")
    M = mode_basis_matrix(D, m)
    self.assertLess(np.abs(M - np.diag(np.diag(M))).max() / np.abs(M).max(), 1e-3)
    for k in range(1, 3):
      lam = k * np.pi
      E0 = np.exp(-2 * lam * y0)
      E1 = np.exp(-2 * lam * (1 - y0))
      th = (1 - E0) / (1 + E0)
      coth = (1 + E1) / (1 - E1)
      exact = a1 * lam * (a1 * th + a2 * coth) / (a1 + a2 * coth * th)
      self.assertLess(abs(M[k - 1, k - 1] - exact) / exact, 0.03, f'k = {k}')

  def test_matrix_rejects_bad_arguments(self):
    with self.assertRaises(ValueError):
      single_side_dirichlet_neumann_matrix(0, 5, np.ones((7, 7)))
    with self.assertRaises(ValueError):
      single_side_dirichlet_neumann_matrix(5, 3, np.ones((5, 5)))
    with self.assertRaises(ValueError):
      single_side_dirichlet_neumann_matrix(5, 5, np.ones((5, 5)))

  def test_fourier_products_keep_device_arrays_together(self):
    """Catch NumPy multipliers applied to device FFTs even on CPU-only runners."""
    class DeviceArray(np.ndarray):
      def __rmul__(self, other):
        if type(other) is np.ndarray:
          raise TypeError("Mixed NumPy and device arrays")
        return super().__rmul__(other)

    n = 7
    a = np.random.default_rng(0).uniform(0.5, 2, (n + 2, n + 2))
    expected = dtn.prepare_a_symmetrically(a, n)
    with patch.object(dtn._Backend, "zeros", lambda b, shape: np.zeros(shape).view(DeviceArray)), \
         patch.object(dtn._Backend, "gather", lambda b, x, i, j: x[np.ix_(i, j)].view(DeviceArray)), \
         patch.object(dtn, "_to_backend", lambda b, x: x.view(DeviceArray)):
      np.testing.assert_array_equal(dtn.prepare_a_symmetrically(a, n), expected)

  @unittest.skipUnless(dtn.gpu_available(), "requires CuPy and CUDA")
  def test_cuda_batched_flux_and_matrix_match_cpu(self):
    n = 8
    a = np.ones((n + 2, n + 2), dtype=np.float32)
    d = np.random.default_rng(0).normal(size=(3, n)).astype(np.float32)
    expected = single_side_dirichlet_neumann_map(d, a, None, device="cpu")
    flux = single_side_dirichlet_neumann_map(d, a, None, device="cuda")
    matrix = single_side_dirichlet_neumann_matrix(n, n, a, device="cuda")
    np.testing.assert_allclose(flux.get(), expected, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(d @ matrix.get().T, expected, rtol=1e-9, atol=1e-9)

  def test_batched_map_matches_the_column_loop(self):
    """A batch of boundary data is solved together, including an empty column."""
    n, batch_size = 7, 3
    XN, YN = nodal_grid(n)
    a = 2 + 0.5 * np.sin(2 * np.pi * XN) * np.sin(2 * np.pi * YN)
    x = np.arange(1, n + 1) / (n + 1)
    batch = np.stack([np.sin(np.pi * x), np.zeros(n), np.sin(3 * np.pi * x)])
    together = single_side_dirichlet_neumann_map(batch, a, None, device="cpu")
    separate = np.stack([
        single_side_dirichlet_neumann_map(batch[j], a, None, device="cpu")
        for j in range(batch_size)])
    self.assertEqual(together.shape, (batch_size, n))
    self.assertLess(np.abs(together - separate).max() / np.abs(separate).max(), 1e-12)
    self.assertLess(np.abs(together[1]).max(), 1e-14)

  def test_batched_solver_matches_single_solves(self):
    """The batched CG stops independently per right hand side."""
    n, batch_size = 7, 3
    XN, YN = nodal_grid(n)
    a = 2 + 0.5 * np.sin(2 * np.pi * XN) * np.sin(2 * np.pi * YN)
    rng = np.random.default_rng(5)
    forcing = np.stack([rng.standard_normal((n, n)), np.zeros((n, n)), np.ones((n, n))])
    together = _uniform_grid_solver_scalar_batch(a, forcing, device="cpu")
    separate = np.stack([
        uniform_grid_solver_scalar(a, forcing[j], device="cpu")
        for j in range(batch_size)])
    self.assertLess(np.abs(together - separate).max() / np.abs(separate).max(), 1e-12)
    self.assertLess(np.abs(together[1]).max(), 1e-14)

if __name__ == '__main__':
  unittest.main()
