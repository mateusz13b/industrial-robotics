"""Things to build scenes from. Every YAML file in objects/ is one; it appears in the editor without any code.

    name: Crate                 shown to the user
    color: "#b5894e"
    mass: 4                     kg, for dropping it
    boxes:                      metres, Z up, the origin in the middle of the bottom
      - {centre: [0, 0, 0.1], size: [0.3, 0.2, 0.2]}

or, instead of boxes, a model next to the file, which is covered with boxes:

    mesh: barrel.obj            OBJ or STL
    scale: 0.001                optional, here for a model in millimetres
"""
import itertools
import re
from dataclasses import dataclass
from functools import lru_cache

import mujoco
import numpy as np
import trimesh
import yaml
from scipy.ndimage import binary_fill_holes
from scipy.spatial.transform import Rotation

from . import ROOT
from .errors import Invalid, NotFound

FOLDER = ROOT / "objects"
MOST_BOXES = 24      # of one object made from a mesh
MOST_IN_SCENE = 160  # boxes of a whole scene


@dataclass(frozen=True)
class Thing:
    id: str
    name: str
    color: str
    mass: float
    boxes: tuple            # of (centre, size), metres
    mesh: str | None        # file name, for drawing
    scale: float
    shift: tuple            # puts the middle of the bottom of the mesh at the origin


def catalogue():
    """All objects, and a message for every file that cannot be used."""
    things, problems = [], {}
    for file in sorted(FOLDER.glob("*.yaml")):
        try:
            things.append(find(file.stem))
        except Invalid as error:
            problems[file.name] = str(error)
    return things, problems


def find(id):
    file = FOLDER / f"{id}.yaml"
    if not re.fullmatch(r"[a-z0-9_]{1,64}", id) or not file.exists():
        raise NotFound(f"no object '{id}'")
    try:
        about = yaml.safe_load(file.read_text(encoding="utf-8"))
        mesh = about.get("mesh")
        changed = (FOLDER / mesh).stat().st_mtime_ns if mesh else 0
        return _read(id, file.stat().st_mtime_ns, changed)
    except Invalid:
        raise
    except Exception as error:  # written by hand, so anything can be wrong with it
        raise Invalid(f"{file.name}: {error}") from error


@lru_cache(maxsize=256)
def _read(id, changed, mesh_changed):
    """The two times are part of the key, so a changed file is read again."""
    about = yaml.safe_load((FOLDER / f"{id}.yaml").read_text(encoding="utf-8"))
    mesh, scale, shift = about.get("mesh"), float(about.get("scale", 1)), (0.0, 0.0, 0.0)
    if mesh:
        if re.search(r"[\\/]", mesh):
            raise Invalid(f"{id}.yaml: the mesh has to lie next to the file")
        shape = trimesh.load(FOLDER / mesh, force="mesh")
        shape.apply_scale(scale)
        low, high = shape.bounds
        shift = tuple(float(v) for v in (-(low[0] + high[0]) / 2, -(low[1] + high[1]) / 2, -low[2]))
        shape.apply_translation(shift)
        boxes = cover(shape)
    else:
        boxes = [(np.array(b["centre"], float), np.array(b["size"], float)) for b in about["boxes"]]
    if not boxes or any(c.shape != (3,) or s.shape != (3,) or (s <= 0).any() or not np.isfinite([c, s]).all() for c, s in boxes):
        raise Invalid(f"{id}.yaml: every box needs a centre and a positive size, three numbers each")
    color = str(about.get("color", "#a89a86"))
    if not re.fullmatch(r"#[0-9a-fA-F]{6}", color):
        raise Invalid(f"{id}.yaml: color has to look like #a89a86")
    mass = float(about.get("mass", 1))
    if not 0 < mass < 1e5:
        raise Invalid(f"{id}.yaml: mass has to be positive")
    return Thing(id, str(about.get("name", id)), color, mass, tuple((tuple(c.tolist()), tuple(s.tolist())) for c, s in boxes), mesh, scale, shift)


def cover(mesh, most=MOST_BOXES):
    """At most `most` boxes that hold a mesh: voxels, merged into blocks, each shrunk to what it holds."""
    points = np.vstack([trimesh.sample.sample_surface(mesh, 40000, seed=0)[0], mesh.vertices])
    low, extent = mesh.bounds[0], np.ptp(mesh.bounds, axis=0)
    for cells in (24, 20, 16, 13, 10, 8, 6, 5, 4, 3, 2, 1):
        pitch = extent.max() / cells
        index = np.minimum(((points - low) / pitch).astype(int), np.maximum(np.ceil(extent / pitch).astype(int) - 1, 0))
        full = np.zeros(index.max(0) + 1, bool)
        full[tuple(index.T)] = True
        solid = np.argwhere(binary_fill_holes(full) & ~full)  # the inside of a closed body
        full[tuple(solid.T)] = True
        owner = _merge(full, most)
        if owner is not None:
            break
    points, index = np.vstack([points, low + (solid + 0.5) * pitch]), np.vstack([index, solid])
    label = owner[tuple(index.T)]
    boxes = []
    for i in range(label.max() + 1):
        inside = points[label == i]
        bottom, top = inside.min(0), inside.max(0)
        # Samples miss the very edge, and a flat sheet needs some thickness.
        boxes.append(((bottom + top) / 2, np.maximum(top - bottom, 0.002) + 0.01 * pitch))
    return boxes


def _merge(full, most):
    """Number of the block that every voxel belongs to, or None when that takes more than `most` blocks."""
    owner, left, count = np.full(full.shape, -1), full.copy(), 0
    while left.any():
        if count == most:
            return None
        best = None
        for start in np.argwhere(left)[:: max(left.sum() // 40, 1)]:
            for order in itertools.permutations(range(3)):
                low, high = start.copy(), start + 1
                for axis in order:
                    for step in (-1, 1):
                        while True:
                            a, b = low.copy(), high.copy()
                            if step > 0:
                                b[axis] += 1
                            else:
                                a[axis] -= 1
                            if a[axis] < 0 or b[axis] > full.shape[axis] or not full[tuple(map(slice, a, b))].all():
                                break
                            low, high = a, b
                block = tuple(map(slice, low, high))
                gain = left[block].sum()
                if best is None or gain > best[0]:
                    best = gain, block
        block = best[1]
        owner[block] = np.where(left[block], count, owner[block])
        left[block] = False
        count += 1
    return owner


def place(items):
    """Boxes of placed objects: items [{"object", "position", "turn"}] to [{"centre", "size", "turn"}]."""
    boxes = []
    for item in items:
        turn = Rotation.from_quat(item["turn"])
        for centre, size in find(item["object"]).boxes:
            boxes.append({"centre": (turn.apply(centre) + item["position"]).tolist(), "size": list(size), "turn": turn.as_quat().tolist()})
    if len(boxes) > MOST_IN_SCENE:
        raise Invalid(f"the objects of this scene have {len(boxes)} parts; at most {MOST_IN_SCENE} are possible")
    return boxes


def drop(items, seconds=6.0):
    """Let the objects fall until they lie still; returns the items with their new places."""
    spec = mujoco.MjSpec()
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone, spec.option.impratio = mujoco.mjtCone.mjCONE_ELLIPTIC, 10
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[50, 50, .1])
    place(items)  # refuses scenes that are too large
    for i, item in enumerate(items):
        thing = find(item["object"])
        body = spec.worldbody.add_body(name=str(i), pos=item["position"], quat=np.roll(item["turn"], 1))
        body.add_freejoint()
        volume = sum(np.prod(size) for _, size in thing.boxes)
        for centre, size in thing.boxes:
            body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=centre, size=np.array(size) / 2, density=thing.mass / volume, friction=[0.8, 0.005, 0.0001])
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    names = lambda c: [int(model.geom_bodyid[g]) for g in c.geom]
    for contact in data.contact[:data.ncon]:
        a, b = names(contact)
        if contact.dist < -0.01 and a and b:
            raise Invalid(f"{find(items[a - 1]['object']).name} and {find(items[b - 1]['object']).name} are inside each other")
    if items:
        # Something pushed into the floor is lifted out first instead of being shot into the air.
        for i, item in enumerate(items):
            lowest = min((Rotation.from_quat(item["turn"]).apply(np.array(c) + np.array(s) / 2 * sign)[2] + item["position"][2])
                         for c, s in find(item["object"]).boxes for sign in itertools.product((-1, 1), repeat=3))
            data.qpos[7 * i + 2] += max(0.001 - lowest, 0)
        quiet = 0
        for _ in range(int(seconds / model.opt.timestep)):
            mujoco.mj_step(model, data)
            quiet = quiet + 1 if np.abs(data.qvel).max() < 0.01 else 0
            if quiet > 50:
                break
    q = data.qpos.reshape(-1, 7)
    return [{"object": item["object"], "position": p[:3].round(4).tolist(), "turn": np.roll(p[3:], -1).round(6).tolist()} for item, p in zip(items, q)]
