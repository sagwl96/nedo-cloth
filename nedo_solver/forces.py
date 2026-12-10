"""External forces computed on the host once per frame (add-on extension, not in nedo): wind."""
import numpy as np

F32 = np.float32
AIR = 1.0  # kg/(m^2 s): wind pressure per m/s of wind speed along the cloth normal

# Turbulence: per axis, 4 travelling waves (wavelength 0.6-2 m, 0.4-1.2 Hz); fixed seed so bakes repeat.
_rng = np.random.default_rng(7)
_K = _rng.normal(size=(3, 4, 3))
_K *= (2 * np.pi / _rng.uniform(0.6, 2.0, (3, 4)))[..., None] / np.linalg.norm(_K, axis=-1, keepdims=True)
_W = 2 * np.pi * _rng.uniform(0.4, 1.2, (3, 4))
_P = _rng.uniform(0, 2 * np.pi, (3, 4))


def turbulence(x, time):
    """(N,3) smooth noise in about [-1, 1] that moves in space and time."""
    phase = np.einsum("nd,awd->naw", x, _K) - _W * time + _P
    return (np.sin(phase).sum(-1) / 2.0).astype(F32)


def wind_force(x, velocity, faces, mass, wind, turb, time, frame_dt):
    """Per-vertex wind force: AIR * area * ((wind - v) . n) n on each vertex's normal (Blender cloth's model),
    with the drag part made implicit over one frame so a strong wind cannot make light cloth unstable."""
    x = np.asarray(x, np.float64)
    tri = x[faces]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])  # length = 2 * area
    normal = np.zeros_like(x)
    for c in range(3):
        np.add.at(normal, faces[:, c], cross)
    nlen = np.linalg.norm(normal, axis=1)
    area = np.bincount(faces.ravel(), np.repeat(np.linalg.norm(cross, axis=1) / 6, 3), minlength=len(x))
    normal /= np.maximum(nlen, 1e-12)[:, None]
    w = np.asarray(wind, np.float64)
    if turb:
        w = w + turb * np.linalg.norm(w) * turbulence(x, time)
    rel = ((w - velocity) * normal).sum(1)
    k = AIR / (1 + AIR * frame_dt * area / np.maximum(mass, 1e-12))
    return (k * area * rel)[:, None] * normal


def _selftest():
    # A flat 1 m^2 plate (normal +y), very heavy: wind along the normal gives AIR * 1 m^2 * speed in total.
    x = np.array([[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1]], F32)
    faces = np.array([[0, 2, 1], [0, 3, 2]])
    mass = np.full(4, 1e6)
    still = np.zeros((4, 3))
    f = wind_force(x, still, faces, mass, (0, 3, 0), 0.0, 0.0, 1 / 30)
    assert np.allclose(f.sum(0), [0, 3 * AIR, 0], atol=1e-4), f.sum(0)
    assert np.allclose(wind_force(x, still, faces, mass, (2, 0, 0), 0.0, 0.0, 1 / 30), 0), "side wind: no force"
    moving = np.tile([0, 3, 0], (4, 1))
    assert np.allclose(wind_force(x, moving, faces, mass, (0, 3, 0), 0.0, 0.0, 1 / 30), 0), "moving with the wind"
    light = wind_force(x, still, faces, np.full(4, 1e-3), (0, 3, 0), 0.0, 0.0, 1 / 30)
    dv = light[:, 1] / 1e-3 / 30  # speed change over one frame: never past the wind speed
    assert (dv > 0).all() and (dv <= 3 + 1e-6).all(), dv
    n = turbulence(np.random.default_rng(0).uniform(-2, 2, (1000, 3)), 1.5)
    assert np.abs(n).max() <= 2.0 and n.std() > 0.2, n.std()
    print("forces selftest ok")


if __name__ == "__main__":
    _selftest()
