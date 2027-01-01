"""Objects, their cover of boxes, and dropping them."""
import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation

from playground import objects
from playground.errors import Invalid, NotFound

UP = [0, 0, 0, 1]
put = lambda name, *position, turn=UP: {"object": name, "position": list(position), "turn": turn}


def test_every_file_of_the_catalogue_works():
    things, problems = objects.catalogue()
    assert problems == {} and {"shelf", "barrel", "bin"} <= {t.id for t in things}
    for thing in things:
        low = min(c[2] - s[2] / 2 for c, s in thing.boxes)
        assert abs(low) < 0.01 and len(thing.boxes) <= objects.MOST_BOXES


@pytest.mark.parametrize("name", ["barrel", "bin"])
def test_boxes_hold_the_mesh_closely(name):
    thing = objects.find(name)
    mesh = trimesh.load(objects.FOLDER / thing.mesh, force="mesh")
    mesh.apply_scale(thing.scale)
    mesh.apply_translation(thing.shift)
    points = trimesh.sample.sample_surface(mesh, 5000, seed=9)[0]
    centre, half = np.array([c for c, _ in thing.boxes]), np.array([s for _, s in thing.boxes]) / 2
    over = np.abs(points[:, None] - centre) - half
    outside = np.linalg.norm(over.clip(0), axis=-1).min(1)
    assert outside.max() < 0.003
    # How far the corners of the boxes stick out of the model.
    corners = (centre[:, None] + half[:, None] * np.array(np.meshgrid(*[[-1, 1]] * 3)).reshape(3, -1).T).reshape(-1, 3)
    hull = mesh.convex_hull
    distance = (corners @ hull.face_normals.T - (hull.face_normals * hull.triangles[:, 0]).sum(1)).max(1)
    assert distance.max() < 0.15 * np.ptp(mesh.bounds, axis=0).max()


def test_an_open_bin_stays_open():
    thing = objects.find("bin")
    middle = np.array([0, 0, 0.1])
    assert not any((np.abs(middle - c) < np.array(s) / 2).all() for c, s in thing.boxes)


def test_things_fall_onto_each_other():
    table, crate, sunk = objects.drop([put("table", 0.6, 0, 0), put("crate", 0.6, 0, 0.9), put("brick", 2, 0, -0.05)])
    assert np.allclose(table["position"], [0.6, 0, 0], atol=0.01)
    assert crate["position"][2] == pytest.approx(0.5, abs=0.01)
    assert sunk["position"][2] == pytest.approx(0, abs=0.01)


def test_a_leaning_thing_lies_down():
    item, = objects.drop([put("column", 0, 0, 0.5, turn=Rotation.from_euler("x", 50, degrees=True).as_quat().tolist())])
    assert abs(Rotation.from_quat(item["turn"]).apply([0, 0, 1])[2]) < 0.05


def test_things_inside_each_other_are_refused():
    with pytest.raises(Invalid, match="Crate and Block"):
        objects.drop([put("crate", 0, 0, 0), put("brick", 0, 0, 0.05)])


def test_bad_files_are_named_and_do_not_hide_the_others(tmp_path, monkeypatch):
    monkeypatch.setattr(objects, "FOLDER", tmp_path)
    (tmp_path / "good.yaml").write_text("boxes: [{centre: [0, 0, 1], size: [1, 1, 2]}]")
    (tmp_path / "flat.yaml").write_text("boxes: [{centre: [0, 0, 1], size: [1, 1, 0]}]")
    (tmp_path / "nothing.yaml").write_text("")
    (tmp_path / "outside.yaml").write_text("mesh: ../secret.stl")
    (tmp_path / "missing.yaml").write_text("mesh: no.stl")
    things, problems = objects.catalogue()
    assert [t.id for t in things] == ["good"]
    assert set(problems) == {"flat.yaml", "nothing.yaml", "outside.yaml", "missing.yaml"}
    with pytest.raises(NotFound):
        objects.find("../x")
