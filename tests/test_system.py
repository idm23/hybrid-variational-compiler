"""Compiled systems: kernels against finite differences, propagation against SciPy, and the
STM and parameter sensitivities against finite differences of whole propagations, through
resets and mode switches."""

import shutil
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
import sympy as sp

from hybrid_variational_compiler.build import Kernels
from hybrid_variational_compiler.graph import FloatArray
from hybrid_variational_compiler.results import PropagationSuccess, Stop, Variations
from hybrid_variational_compiler.system import Event, ModeFlag, System

pytestmark = pytest.mark.skipif(shutil.which("cc") is None and shutil.which("gcc") is None,
                                reason="no C compiler")
scipy_integrate = pytest.importorskip("scipy.integrate")

t = sp.Symbol("t", real=True)
RTOL, ATOL = 1e-12, 1e-14


@pytest.fixture(scope="module")
def cache(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A kernel cache shared by this module's tests."""
    return tmp_path_factory.mktemp("hvc-cache")


def pendulum() -> System:
    """A damped, forced pendulum with a guard that only marks events."""
    th, om = sp.symbols("theta omega", real=True)
    b, k, force = sp.symbols("b k A", real=True)
    return System.from_sympy(t, [th, om], [om, -b * om - k * sp.sin(th) + force * sp.cos(t)],
                             params=[b, k, force], events=[Event(th - 0.5, name="mark")],
                             name="pendulum")


def ball(terminal: bool = False) -> System:
    """A bouncing ball that loses speed at each bounce, or stops at the first when ``terminal``."""
    h, v, g, e = sp.symbols("h v g e", real=True)
    return System.from_sympy(t, [h, v], [v, -g], params=[g, e],
                             events=[Event(h, reset=[h, -e * v], terminal=terminal)],
                             name="ball_terminal" if terminal else "ball")


def bang_bang() -> System:
    """x'' = u, u = +1 on flag 1 and -1 on flag 0; the flag turns on where x crosses a
    going down and off where it crosses going up."""
    x, v, a, on = sp.symbols("x v a on", real=True)
    return System.from_sympy(t, [x, v], [v, 2 * on - 1], params=[a], modes=[on],
                             events=[Event(x - a, flag=ModeFlag(0, on_when=-1))], name="bang_bang")


def oscillators() -> System:
    """Two independent oscillators: Phi has two empty 2 x 2 blocks."""
    x1, v1, x2, v2, w1, w2 = sp.symbols("x1 v1 x2 v2 w1 w2", real=True)
    return System.from_sympy(t, [x1, v1, x2, v2],
                             [v1, -w1 ** 2 * x1 - 0.1 * v1 ** 3, v2, -w2 ** 2 * sp.sin(x2)],
                             params=[w1, w2], name="oscillators")


def fd_jacobian(fn: Callable[[FloatArray], npt.ArrayLike], x0: npt.ArrayLike, h: float = 1e-6) -> FloatArray:
    """Central-difference Jacobian of ``fn`` at ``x0``, one row per output."""
    x = np.asarray(x0, dtype=float)
    cols = []
    for j in range(len(x)):
        e = np.zeros_like(x)
        e[j] = h
        cols.append((np.asarray(fn(x + e)) - np.asarray(fn(x - e))) / (2 * h))
    return np.array(cols).T


def check_sensitivities(k: Kernels, t0: float, x0: Sequence[float], t1: float, p: Sequence[float],
                        mode: Sequence[float] | None = None,
                        rtol: float = 2e-5) -> tuple[PropagationSuccess, Variations]:
    """Propagate with the STM and parameter sensitivities, check both against differences and return them."""
    r = k.propagate(t0, x0, t1, p, mode, stm=True, sensitivities=True, rtol=RTOL, atol=ATOL)
    assert isinstance(r, PropagationSuccess) and r.stop is Stop.FINISHED
    assert r.variations is not None

    def end(x: npt.ArrayLike, q: npt.ArrayLike) -> FloatArray:
        return k.propagate(t0, x, t1, q, mode, rtol=RTOL, atol=ATOL).x

    phi_fd = fd_jacobian(lambda x: end(x, p), x0)
    psi_fd = fd_jacobian(lambda q: end(x0, q), p)
    assert r.variations.Phi == pytest.approx(phi_fd, rel=rtol, abs=rtol)
    assert r.variations.Psi == pytest.approx(psi_fd, rel=rtol, abs=rtol)
    return r, r.variations


def check_kernels_at(k: Kernels, tt: float, x: FloatArray, p: FloatArray, w: FloatArray, v: FloatArray) -> None:
    """Every kernel of ``k`` at one point, against finite differences of ``rhs``."""
    jac = k.jacobian(tt, x, p)
    assert pytest.approx(fd_jacobian(lambda y: k.rhs(tt, y, p), x), rel=1e-7) == jac
    assert k.dfdp(tt, x, p) == pytest.approx(fd_jacobian(lambda q: k.rhs(tt, x, q), p), rel=1e-7)
    assert k.dfdt(tt, x, p) == pytest.approx(fd_jacobian(lambda s: k.rhs(s[0], x, p), [tt])[:, 0], rel=1e-7)
    w_x, w_p = k.vjp(tt, x, w, p)
    assert w_x == pytest.approx(w @ jac, rel=1e-13) and w_p == pytest.approx(w @ k.dfdp(tt, x, p))
    assert k.jvp(tt, x, v, p) == pytest.approx(jac @ v, rel=1e-13)
    gt, gx, gp = k.guard_gradient(tt, x, p)
    assert gx == pytest.approx(fd_jacobian(lambda y: k.guards(tt, y, p), x), abs=1e-8)
    assert gt == pytest.approx([0.0]) and gp.shape == (1, 3)


def test_kernels_against_finite_differences(cache: Path) -> None:
    """Every compiled kernel matches differences of the rates, and resets match their closed form."""
    k = pendulum().compile(cache_dir=cache)
    rng = np.random.default_rng(0)
    for _ in range(3):
        x, p, tt = rng.normal(size=2), rng.uniform(0.2, 2, size=3), rng.uniform(0, 3)
        check_kernels_at(k, tt, x, p, rng.normal(size=2), rng.normal(size=2))
    kb = ball().compile(cache_dir=cache)
    x, p = np.array([0.0, -3.0]), np.array([9.81, 0.7])
    assert kb.reset(0, 0.0, x, p) == pytest.approx([0.0, 2.1])
    reset_x, _, reset_p = kb.reset_jacobian(0, 0.0, x, p)
    assert reset_x == pytest.approx(np.array([[1, 0], [0, -0.7]]))
    assert reset_p == pytest.approx(np.array([[0, 0], [0, 3.0]]))


def test_propagation_matches_scipy(cache: Path) -> None:
    """A propagation ends where SciPy's does, with its guard crossings recorded."""
    k = pendulum().compile(cache_dir=cache)
    p = [0.3, 1.5, 0.4]
    r = k.propagate(0.0, [1.0, 0.0], 6.0, p, rtol=RTOL, atol=ATOL)
    ref = scipy_integrate.solve_ivp(lambda s, y: k.rhs(s, y, p), (0, 6), [1.0, 0.0],
                                    method="DOP853", rtol=1e-12, atol=1e-14)
    assert isinstance(r, PropagationSuccess) and r.stop is Stop.FINISHED and r.t == 6.0
    assert r.x == pytest.approx(ref.y[:, -1], rel=1e-9, abs=1e-11)
    assert len(r.event_t) >= 1            # the marks, which change nothing
    first = float(r.event_t[0])
    assert k.guards(first, k.propagate(0, [1, 0], first, p, rtol=RTOL, atol=ATOL).x,
                    p)[0] == pytest.approx(0.0, abs=1e-9)


def test_stm_and_sensitivities_of_a_smooth_flow(cache: Path) -> None:
    """Without jumps, the STM and the sensitivities match differences."""
    k = pendulum().compile(cache_dir=cache)
    check_sensitivities(k, 0.0, [1.0, 0.2], 4.0, [0.3, 1.5, 0.4])


def test_sparse_stm_holds_only_what_it_can(cache: Path) -> None:
    """Independent subsystems store only their own blocks of the STM."""
    sys_ = oscillators()
    k = sys_.compile(cache_dir=cache)
    assert k.module.SPARSE_STM and k.module.N_PHI == 8
    _, variations = check_sensitivities(k, 0.0, [0.5, 0.0, 0.3, 0.1], 3.0, [1.2, 0.9])
    phi = variations.Phi
    assert phi[:2, 2:] == pytest.approx(0) and phi[2:, :2] == pytest.approx(0)


def test_bouncing_ball_resets_and_its_sensitivities_jump(cache: Path) -> None:
    """Bounces happen at their closed-form times and the sensitivities stay right across them."""
    k = ball().compile(cache_dir=cache)
    g, e = 9.81, 0.8
    r, _ = check_sensitivities(k, 0.0, [1.0, 0.0], 2.0, [g, e])
    t1 = np.sqrt(2 / g)
    v1 = e * g * t1
    assert r.event_t[:3] == pytest.approx([t1, t1 + 2 * v1 / g, t1 + 2 * v1 / g * (1 + e)],
                                             rel=1e-9)


def test_a_terminal_event_ends_the_integration(cache: Path) -> None:
    """A terminal event stops at the crossing, after its reset."""
    k = ball(terminal=True).compile(cache_dir=cache)
    r = k.propagate(0.0, [2.0, 1.0], 10.0, [9.81, 0.5], stm=True)
    t_hit = (1.0 + np.sqrt(1.0 + 2 * 9.81 * 2.0)) / 9.81
    assert isinstance(r, PropagationSuccess) and r.stop is Stop.TERMINAL
    assert r.t == pytest.approx(t_hit, rel=1e-10)
    assert r.x == pytest.approx([0.0, 0.5 * (9.81 * t_hit - 1.0)], abs=1e-9)


def test_mode_flags_follow_the_crossing_and_the_stm_jumps(cache: Path) -> None:
    """From x = 1, v = -1 with u = -1: down through x = 0.5 at t = sqrt(2) - 1 (u turns
    to +1), a turn at x = -0.5, and back up through 0.5 at t = 3 sqrt(2) - 1 (u off)."""
    k = bang_bang().compile(cache_dir=cache)
    r = k.propagate(0.0, [1.0, -1.0], 4.0, [0.5], [0.0], rtol=RTOL, atol=ATOL)
    assert list(r.event_k) == [0, 0] and r.mode == pytest.approx([0.0])
    assert r.event_t == pytest.approx([np.sqrt(2) - 1, 3 * np.sqrt(2) - 1], rel=1e-10)
    r = k.propagate(0.0, [1.0, -1.0], 1.0, [0.5], [0.0], rtol=RTOL, atol=ATOL)
    assert r.mode == pytest.approx([1.0])
    check_sensitivities(k, 0.0, [1.0, -1.0], 4.0, [0.5], [0.0])


def test_dynamics_plugs_into_fni(cache: Path) -> None:
    """The compiled dynamics also run under FNI's own ``solve_ivp``."""
    from fast_numerical_integration.integrators import solve_ivp
    k = pendulum().compile(cache_dir=cache)
    p = [0.3, 1.5, 0.4]
    sol = solve_ivp(k.Dynamics(p), (0.0, 2.0), [1.0, 0.0], method="DOP853", rtol=1e-12,
                    atol=1e-14)
    assert sol.y[:, -1] == pytest.approx(k.propagate(0.0, [1.0, 0.0], 2.0, p, rtol=RTOL, atol=ATOL).x,
                                         rel=1e-9)


def test_builds_are_cached(cache: Path) -> None:
    """A second compile of the same system loads the first one's module."""
    pendulum().compile(cache_dir=cache)
    start = time.perf_counter()
    k = pendulum().compile(cache_dir=cache)
    assert time.perf_counter() - start < 1.0
    assert k.path.exists()


def kink() -> System:
    """x' = 1 below 1 and x above: continuous rates with a kink at x = 1, marked by a
    guard. From 0, x = t to t = 1, then exp(t - 1)."""
    x = sp.Symbol("x", real=True)
    return System.from_sympy(t, [x], [1 + sp.Max(0, x - 1)], events=[Event(x - 1, name="kink")],
                             name="kink")


def test_step_to_event_crosses_a_kink_at_the_tolerance(cache: Path) -> None:
    """On the step's interpolant the STM carries the step's error from past the kink
    (the Jacobian jumps there); stepped to the event, it is at the tolerance:
    dx(3)/dx0 = exp(3 - (1 - x0)) = x(3)."""
    k = kink().compile(cache_dir=cache)
    errors = {}
    for step_to in (False, True):
        r = k.propagate(0.0, [0.0], 3.0, stm=True, method="DOP853", rtol=1e-9, atol=1e-11,
                        step_to_event=step_to)
        assert isinstance(r, PropagationSuccess) and r.stop is Stop.FINISHED and len(r.event_t) == 1
        assert r.x[0] == pytest.approx(np.exp(2.0), rel=1e-9)
        assert r.variations is not None
        phi = r.variations.Phi
        errors[step_to] = abs(phi[0, 0] / np.exp(2.0) - 1)
        if step_to:
            assert r.event_t[0] == pytest.approx(1.0, abs=1e-12)
    assert errors[True] < 1e-9 and errors[True] < errors[False] / 10


def test_interior_detection_finds_a_crossing_pair(cache: Path) -> None:
    """The pendulum's angle dips through the marker and back within long steps; with
    interior detection both crossings are found, as SciPy finds them at small steps."""
    k = pendulum().compile(cache_dir=cache)
    p = [0.0, 1.0, 0.0]
    x0 = [0.0, np.sqrt(2 * (1 - np.cos(0.52)))]          # peaks at 0.52, just past the guard
    plain = k.propagate(0.0, x0, 4.0, p, max_step=10.0)
    inner = k.propagate(0.0, x0, 4.0, p, max_step=10.0, event_detection="interior", n_interior=16)
    assert len(inner.event_t) == 2 >= len(plain.event_t)
    with pytest.raises(ValueError):
        k.propagate(0.0, x0, 1.0, p, event_detection="midpoints")
