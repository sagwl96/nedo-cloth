"""Config dataclasses mirroring nedo/config.py (defaults = nedo's config.yaml)."""
import json
from dataclasses import dataclass, field, fields, replace
from pathlib import Path


@dataclass(frozen=True)
class Material:
    density: float = 0.2
    tri_ke: float = 10.0
    tri_ka: float = 20.0
    edge_ke: float = 1e-3
    friction: float = 0.6
    cloth_friction: float | None = None


@dataclass(frozen=True)
class TetMaterial:
    """Soft (volumetric) bodies: nedo's TetMaterial (Stable Neo-Hookean)."""
    density: float = 1000.0
    young_modulus: float = 100000.0
    poisson_ratio: float = 0.4
    friction: float = 0.6
    cloth_friction: float | None = None
    lame_shift: bool = True

    @property
    def lame(self) -> tuple[float, float]:
        e, nu = self.young_modulus, self.poisson_ratio
        mu = e / (2.0 * (1.0 + nu))
        lam = e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
        return mu, (lam + mu if self.lame_shift else lam)


@dataclass(frozen=True)
class PhysicsConfig:
    dt: float = 1 / 300
    gravity: float = 9.81
    damping_rate: float = 0.0
    body_contact_radius: float = 0.002
    body_contact_stiffness: float = 1000.0
    cloth_contact_radius: float = 0.002
    cloth_contact_stiffness: float = 1000.0
    friction_eps: float = 0.01


@dataclass(frozen=True)
class SolverConfig:
    iterations: int = 30
    reuse_contacts: bool = True
    dat: bool = True
    query_radius: float = 0.02
    dat_gamma: float = 0.85
    initialization: str = "adaptive"
    filter_rings: int = 2
    edge_eps: float = 1e-5
    rest_exclusion_radius: float = 0.0  # soft bodies: surface pairs this close at rest never collide
    track_body: bool = False  # add-on extension (fast colliders): see cpu.BodyQuery


@dataclass(frozen=True)
class Config:
    material: Material = field(default_factory=Material)
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    solver: SolverConfig = field(default_factory=SolverConfig)


def _known(cls, values):
    # nedo-only keys (cuda_graph, buffer reserves, network) do not change the result.
    names = {f.name for f in fields(cls)}
    return {k: v for k, v in (values or {}).items() if k in names}


def read_plan(path: Path) -> dict:
    text = Path(path).read_text()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        import yaml  # only nedo's own example configs need it
        return yaml.safe_load(text) or {}


def load_config(plan: dict, plan_dir: Path) -> Config:
    base = {}
    ref = plan.get("base_config")
    if ref and "__REPO__" not in ref and (plan_dir / ref).exists():
        base = read_plan(plan_dir / ref)
    sections = {"material": Material, "physics": PhysicsConfig, "solver": SolverConfig}
    config = Config(**{n: cls(**_known(cls, base.get(n))) for n, cls in sections.items()})
    for name, cls in sections.items():
        config = replace(config, **{name: replace(getattr(config, name), **_known(cls, plan.get(name)))})
    return config
