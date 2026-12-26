import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import processor  # noqa: E402


def run(tmp_path, source, **params):
    request = {"input": {"filePath": str(source)}, "params": params, "workspaceDir": str(tmp_path)}
    result = subprocess.run([sys.executable, str(ROOT / "processor.py")], input=json.dumps(request) + "\n",
                            capture_output=True, text=True, timeout=300)
    return [json.loads(line) for line in result.stdout.splitlines()]


def test_mixed_directions_reach_the_target_and_are_fixed(tmp_path):
    ball = trimesh.creation.icosphere(subdivisions=6)
    faces = ball.faces.copy()
    flipped = np.random.default_rng(0).random(len(faces)) < 0.5
    faces[flipped] = faces[flipped][:, ::-1]
    speck = trimesh.creation.icosphere(subdivisions=1, radius=0.002)
    speck.apply_translation((1.2, 0, 0))
    mixed = trimesh.util.concatenate([trimesh.Trimesh(ball.vertices, faces, process=False), speck])
    path = tmp_path / "é.glb"
    mixed.export(path)
    assert processor.mixed_edges(processor.load(path)) > 0.4
    messages = run(tmp_path, path, target_faces=2000, rebuild="no")
    assert messages[-1]["type"] == "done", messages[-1]
    out = trimesh.load(messages[-1]["result"]["filePath"], force="mesh")
    assert abs(len(out.faces) - 2000) < 50
    assert out.is_winding_consistent and abs(out.volume / ball.volume - 1) < 0.02
    assert out.bounds[1][0] < 1.05  # the speck is gone


def test_small_mesh_and_missing_file(tmp_path):
    path = tmp_path / "box.glb"
    trimesh.creation.box().export(path)
    out = trimesh.load(run(tmp_path, path, rebuild="no")[-1]["result"]["filePath"], force="mesh")
    assert len(out.faces) == 12 and abs(out.volume - 1) < 1e-6
    assert "Connect a mesh" in run(tmp_path, tmp_path / "none.glb")[-1]["message"]


def test_rebuild_closes_holes_and_drops_inner_walls(tmp_path):
    ball = trimesh.creation.icosphere(subdivisions=6)
    rng = np.random.default_rng(1)
    faces = ball.faces[rng.random(len(ball.faces)) > 0.03].copy()
    flipped = rng.random(len(faces)) < 0.4
    faces[flipped] = faces[flipped][:, ::-1]
    inner = trimesh.creation.icosphere(subdivisions=4, radius=0.9)
    broken = trimesh.util.concatenate([trimesh.Trimesh(ball.vertices, faces, process=False), inner])
    path = tmp_path / "broken.glb"
    broken.export(path)
    messages = run(tmp_path, path, target_faces=3000)
    assert messages[-1]["type"] == "done", messages[-1]
    out = trimesh.load(messages[-1]["result"]["filePath"], force="mesh")
    assert out.is_watertight and out.is_winding_consistent and out.body_count == 1
    assert abs(out.volume / ball.volume - 1) < 0.02


def test_rebuild_keeps_narrow_gaps_open():
    """A slot too narrow for the hole plugging is not a hole: it must stay open."""
    from rebuild import rebuild

    left = trimesh.creation.box((1, 1, 1))
    left.apply_translation((-0.52, 0, 0))
    right = trimesh.creation.box((1, 1, 1))
    right.apply_translation((0.52, 0, 0))
    bridge = trimesh.creation.box((0.5, 0.5, 0.2))
    bridge.apply_translation((0, 0, -0.55))
    pair = trimesh.util.concatenate([left, right, bridge])
    out = rebuild(np.asarray(pair.vertices), np.asarray(pair.faces), resolution=150, seal=3)
    assert out.is_watertight
    assert not out.contains([[0, 0, 0.2], [0, 0.4, 0], [0, 0, 0.45]]).any()


def test_rebuild_closes_hollow_body():
    """A hollow ball with a wide hole becomes solid; the inside stays when asked."""
    from rebuild import rebuild

    outer, inner = trimesh.creation.icosphere(4), trimesh.creation.icosphere(4, radius=0.96)
    inner.invert()
    shell = trimesh.util.concatenate([outer, inner])
    shell.update_faces(shell.triangles_center[:, 2] > -0.95)
    points, faces = np.asarray(shell.vertices), np.asarray(shell.faces)
    closed = rebuild(points, faces, resolution=128)
    assert closed.is_watertight and closed.volume > 3.8
    assert closed.vertices[:, 2].min() < -0.85  # closed at the opening, not further in
    assert rebuild(points, faces, resolution=128, opening=0).volume < 1.5


def test_rebuild_closes_open_boots():
    """Boots without soles are closed near the ground. What stands around free air above stays as it is."""
    from rebuild import rebuild

    def boot(at):
        outer = trimesh.creation.box((0.1, 0.1, 0.22), transform=trimesh.transformations.translation_matrix((at, 0.05, 0)))
        inner = trimesh.creation.box((0.08, 0.1, 0.20), transform=trimesh.transformations.translation_matrix((at, 0.04, 0)))
        return outer, inner

    pieces = []
    for at in (-0.12, 0.12):
        for shape in boot(at):
            shape.update_faces(shape.face_normals[:, 1] > -0.9)  # no floor
            pieces.append(shape)
        pieces.append(trimesh.creation.box((0.09, 0.9, 0.15), transform=trimesh.transformations.translation_matrix((at, 0.55, 0))))
    legs = trimesh.util.concatenate(pieces)
    out = rebuild(np.asarray(legs.vertices), np.asarray(legs.faces), resolution=256)
    full = 2 * (0.1 * 0.1 * 0.22 + 0.09 * 0.9 * 0.15)
    assert out.is_watertight and out.volume == pytest.approx(full, rel=0.12)
    assert out.vertices[np.abs(out.vertices[:, 0]) < 0.05].size == 0  # nothing between the feet
