"""Compiled systems: kernels against finite differences, propagation against SciPy, and the
STM and parameter sensitivities against finite differences of whole propagations, through
resets and mode switches."""

import shutil
import time

import numpy as np
import pytest
import sympy as sp

from hybrid_variational_compiler.system import Event, System

pytestmark = pytest.mark.skipif(shutil.which("cc") is None and shutil.which("gcc") is None,
                                reason="no C compiler")
scipy_integrate = pytest.importorskip("scipy.integrate")

t = sp.Symbol("t", real=True)
TIGHT = dict(rtol=1e-12, atol=1e-14)


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    return tmp_path_factory.mktemp("hvc-cache")


def pendulum():
    """A damped, forced pendulum with a guard that only marks events."""
    th, om = sp.symbols("theta omega", real=True)
    b, k, A = sp.symbols("b k A", real=True)
    return System.from_sympy(t, [th, om], [om, -b * om - k * sp.sin(th) + A * sp.cos(t)],
                             params=[b, k, A], events=[Event(th - 0.5, name="mark")],
                             name="pendulum")


def ball(terminal=False):
    h, v, g, e = sp.symbols("h v g e", real=True)
    return System.from_sympy(t, [h, v], [v, -g], params=[g, e],
                             events=[Event(h, reset=[h, -e * v], terminal=terminal)],
                             name="ball_terminal" if terminal else "ball")


def bang_bang():
    """x'' = u, u = +1 on flag 1 and -1 on flag 0; the flag turns on where x crosses a
    going down and off where it crosses going up."""
    x, v, a, on = sp.symbols("x v a on", real=True)
    return System.from_sympy(t, [x, v], [v, 2 * on - 1], params=[a], modes=[on],
                             events=[Event(x - a, flag=0, on_when=-1)], name="bang_bang")


def oscillators():
    """Two independent oscillators: Phi has two empty 2 x 2 blocks."""
    x1, v1, x2, v2, w1, w2 = sp.symbols("x1 v1 x2 v2 w1 w2", real=True)
    return System.from_sympy(t, [x1, v1, x2, v2],
                             [v1, -w1 ** 2 * x1 - 0.1 * v1 ** 3, v2, -w2 ** 2 * sp.sin(x2)],
                             params=[w1, w2], name="oscillators")


def fd_jacobian(fn, x0, h=1e-6):
    x0 = np.asarray(x0, dtype=float)
    cols = []
    for j in range(len(x0)):
        e = np.zeros_like(x0)
        e[j] = h
        cols.append((np.asarray(fn(x0 + e)) - np.asarray(fn(x0 - e))) / (2 * h))
    return np.array(cols).T


def check_sensitivities(k, t0, x0, t1, p, mode=None, rtol=2e-5):
    r = k.propagate(t0, x0, t1, p, mode, stm=True, sensitivities=True, **TIGHT)
    assert r["status"] == 0
    Phi_fd = fd_jacobian(lambda x: k.propagate(t0, x, t1, p, mode, **TIGHT)["x"], x0)
    Psi_fd = fd_jacobian(lambda q: k.propagate(t0, x0, t1, q, mode, **TIGHT)["x"], p)
    assert r["Phi"] == pytest.approx(Phi_fd, rel=rtol, abs=rtol)
    assert r["Psi"] == pytest.approx(Psi_fd, rel=rtol, abs=rtol)
    return r


def test_kernels_against_finite_differences(cache):
    k = pendulum().compile(cache_dir=cache)
    rng = np.random.default_rng(0)
    for _ in range(3):
        x, p, tt = rng.normal(size=2), rng.uniform(0.2, 2, size=3), rng.uniform(0, 3)
        A = k.jacobian(tt, x, p)
        assert A == pytest.approx(fd_jacobian(lambda y: k.rhs(tt, y, p), x), rel=1e-7)
        assert k.dfdp(tt, x, p) == pytest.approx(fd_jacobian(lambda q: k.rhs(tt, x, q), p),
                                                 rel=1e-7)
        assert k.dfdt(tt, x, p) == pytest.approx(
            fd_jacobian(lambda s: k.rhs(s[0], x, p), [tt])[:, 0], rel=1e-7)
        w, v = rng.normal(size=2), rng.normal(size=2)
        wA, wB = k.vjp(tt, x, w, p)
        assert wA == pytest.approx(w @ A, rel=1e-13) and wB == pytest.approx(w @ k.dfdp(tt, x, p))
        assert k.jvp(tt, x, v, p) == pytest.approx(A @ v, rel=1e-13)
        gt, gx, gp = k.guard_gradient(tt, x, p)
        assert gx == pytest.approx(fd_jacobian(lambda y: k.guards(tt, y, p), x), abs=1e-8)
        assert gt == pytest.approx([0.0]) and gp.shape == (1, 3)
    kb = ball().compile(cache_dir=cache)
    x, p = np.array([0.0, -3.0]), np.array([9.81, 0.7])
    assert kb.reset(0, 0.0, x, p) == pytest.approx([0.0, 2.1])
    Rx, Rt, Rp = kb.reset_jacobian(0, 0.0, x, p)
    assert Rx == pytest.approx(np.array([[1, 0], [0, -0.7]]))
    assert Rp == pytest.approx(np.array([[0, 0], [0, 3.0]]))


def test_propagation_matches_scipy(cache):
    k = pendulum().compile(cache_dir=cache)
    p = [0.3, 1.5, 0.4]
    r = k.propagate(0.0, [1.0, 0.0], 6.0, p, **TIGHT)
    ref = scipy_integrate.solve_ivp(lambda s, y: k.rhs(s, y, p), (0, 6), [1.0, 0.0],
                                    method="DOP853", rtol=1e-12, atol=1e-14)
    assert r["status"] == 0 and r["t"] == 6.0
    assert r["x"] == pytest.approx(ref.y[:, -1], rel=1e-9, abs=1e-11)
    assert len(r["event_t"]) >= 1            # the marks, which change nothing
    assert k.guards(r["event_t"][0], k.propagate(0, [1, 0], r["event_t"][0], p, **TIGHT)["x"],
                    p)[0] == pytest.approx(0.0, abs=1e-9)


def test_stm_and_sensitivities_of_a_smooth_flow(cache):
    k = pendulum().compile(cache_dir=cache)
    check_sensitivities(k, 0.0, [1.0, 0.2], 4.0, [0.3, 1.5, 0.4])


def test_sparse_stm_holds_only_what_it_can(cache):
    sys_ = oscillators()
    k = sys_.compile(cache_dir=cache)
    assert k.SPARSE_STM and k.N_PHI == 8
    r = check_sensitivities(k, 0.0, [0.5, 0.0, 0.3, 0.1], 3.0, [1.2, 0.9])
    assert r["Phi"][:2, 2:] == pytest.approx(0) and r["Phi"][2:, :2] == pytest.approx(0)


def test_bouncing_ball_resets_and_its_sensitivities_jump(cache):
    k = ball().compile(cache_dir=cache)
    g, e = 9.81, 0.8
    r = check_sensitivities(k, 0.0, [1.0, 0.0], 2.0, [g, e])
    t1 = np.sqrt(2 / g)
    v1 = e * g * t1
    assert r["event_t"][:3] == pytest.approx([t1, t1 + 2 * v1 / g, t1 + 2 * v1 / g * (1 + e)],
                                             rel=1e-9)


def test_a_terminal_event_ends_the_integration(cache):
    k = ball(terminal=True).compile(cache_dir=cache)
    r = k.propagate(0.0, [2.0, 1.0], 10.0, [9.81, 0.5], stm=True)
    t_hit = (1.0 + np.sqrt(1.0 + 2 * 9.81 * 2.0)) / 9.81
    assert r["status"] == 1 and r["t"] == pytest.approx(t_hit, rel=1e-10)
    assert r["x"] == pytest.approx([0.0, 0.5 * (9.81 * t_hit - 1.0)], abs=1e-9)


def test_mode_flags_follow_the_crossing_and_the_stm_jumps(cache):
    """From x = 1, v = -1 with u = -1: down through x = 0.5 at t = sqrt(2) - 1 (u turns
    to +1), a turn at x = -0.5, and back up through 0.5 at t = 3 sqrt(2) - 1 (u off)."""
    k = bang_bang().compile(cache_dir=cache)
    r = k.propagate(0.0, [1.0, -1.0], 4.0, [0.5], [0.0], **TIGHT)
    assert list(r["event_k"]) == [0, 0] and r["mode"] == pytest.approx([0.0])
    assert r["event_t"] == pytest.approx([np.sqrt(2) - 1, 3 * np.sqrt(2) - 1], rel=1e-10)
    r = k.propagate(0.0, [1.0, -1.0], 1.0, [0.5], [0.0], **TIGHT)
    assert r["mode"] == pytest.approx([1.0])
    check_sensitivities(k, 0.0, [1.0, -1.0], 4.0, [0.5], [0.0])


def test_dynamics_plugs_into_fni(cache):
    from fast_numerical_integration.integrators import solve_ivp
    k = pendulum().compile(cache_dir=cache)
    p = [0.3, 1.5, 0.4]
    sol = solve_ivp(k.Dynamics(p), (0.0, 2.0), [1.0, 0.0], method="DOP853", rtol=1e-12,
                    atol=1e-14)
    assert sol.y[:, -1] == pytest.approx(k.propagate(0.0, [1.0, 0.0], 2.0, p, **TIGHT)["x"],
                                         rel=1e-9)


def test_builds_are_cached(cache):
    pendulum().compile(cache_dir=cache)
    start = time.perf_counter()
    k = pendulum().compile(cache_dir=cache)
    assert time.perf_counter() - start < 1.0
    assert k.path.exists()


def kink():
    """x' = 1 below 1 and x above: continuous rates with a kink at x = 1, marked by a
    guard. From 0, x = t to t = 1, then exp(t - 1)."""
    x = sp.Symbol("x", real=True)
    return System.from_sympy(t, [x], [1 + sp.Max(0, x - 1)], events=[Event(x - 1, name="kink")],
                             name="kink")


def test_step_to_event_crosses_a_kink_at_the_tolerance(cache):
    """On the step's interpolant the STM carries the step's error from past the kink
    (the Jacobian jumps there); stepped to the event, it is at the tolerance:
    dx(3)/dx0 = exp(3 - (1 - x0)) = x(3)."""
    k = kink().compile(cache_dir=cache)
    errors = {}
    for step_to in (False, True):
        r = k.propagate(0.0, [0.0], 3.0, stm=True, method="DOP853", rtol=1e-9, atol=1e-11,
                        step_to_event=step_to)
        assert r["status"] == 0 and len(r["event_t"]) == 1
        assert r["x"][0] == pytest.approx(np.exp(2.0), rel=1e-9)
        errors[step_to] = abs(r["Phi"][0, 0] / np.exp(2.0) - 1)
        if step_to:
            assert r["event_t"][0] == pytest.approx(1.0, abs=1e-12)
    assert errors[True] < 1e-9 and errors[True] < errors[False] / 10


def test_interior_detection_finds_a_crossing_pair(cache):
    """The pendulum's angle dips through the marker and back within long steps; with
    interior detection both crossings are found, as SciPy finds them at small steps."""
    k = pendulum().compile(cache_dir=cache)
    p = [0.0, 1.0, 0.0]
    x0 = [0.0, np.sqrt(2 * (1 - np.cos(0.52)))]          # peaks at 0.52, just past the guard
    plain = k.propagate(0.0, x0, 4.0, p, max_step=10.0)
    inner = k.propagate(0.0, x0, 4.0, p, max_step=10.0, event_detection="interior", n_interior=16)
    assert len(inner["event_t"]) == 2 >= len(plain["event_t"])
    with pytest.raises(ValueError):
        k.propagate(0.0, x0, 1.0, p, event_detection="midpoints")
