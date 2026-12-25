"""Clean Decimate: a Modly process node.

Protocol: one JSON line on stdin { input, params, workspaceDir }, JSON lines on stdout
{ type: progress | log | done | error }.

Edge-collapse simplifiers that rely on face winding (such as meshoptimizer) lock the areas where neighbouring faces
point in opposite directions, then over-collapse everything else to reach the target. MeshLab's quadric edge collapse
does not depend on the winding, so it is used here; the faces are turned outwards afterwards, on the light mesh.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pymeshlab
import trimesh


def emit(message: dict):
    print(json.dumps(message), flush=True)


def log(text: str):
    emit({"type": "log", "message": text})


def progress(percent: int, label: str):
    emit({"type": "progress", "percent": percent, "label": label})


def mixed_edges(mesh: trimesh.Trimesh) -> float:
    """Share of the edges between two faces that point in opposite directions."""
    edges = mesh.edges
    low, high = edges.min(axis=1).astype(np.int64), edges.max(axis=1)
    order = np.argsort(low * len(mesh.vertices) + high, kind="stable")
    keys, forward = (low * len(mesh.vertices) + high)[order], (edges[:, 0] < edges[:, 1])[order]
    starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
    counts = np.diff(np.r_[starts, len(keys)])
    pairs = starts[counts == 2]
    return float((forward[pairs] == forward[pairs + 1]).mean()) if len(pairs) else 0.0


def load(path: Path) -> trimesh.Trimesh:
    source = trimesh.load(str(path), force="mesh")
    mesh = trimesh.Trimesh(source.vertices, source.faces, process=False)
    mesh.merge_vertices()  # also joins the copies made by UV seams
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()
    if not len(mesh.faces):
        raise ValueError("This mesh has no triangles.")
    return mesh


def drop_small_pieces(mesh: trimesh.Trimesh, percent: float) -> trimesh.Trimesh:
    """Remove the loose pieces whose bounding box is smaller than percent of the model's."""
    if percent <= 0:
        return mesh
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n, edges = len(mesh.vertices), mesh.edges
    _, label = connected_components(coo_matrix((np.ones(len(edges), bool), (edges[:, 0], edges[:, 1])), (n, n)), False)
    low, high = np.full((label.max() + 1, 3), np.inf), np.full((label.max() + 1, 3), -np.inf)
    np.minimum.at(low, label, mesh.vertices)
    np.maximum.at(high, label, mesh.vertices)
    size = np.linalg.norm(high - low, axis=1)
    keep = size >= percent / 100 * np.linalg.norm(mesh.extents)
    keep[size.argmax()] = True
    if not keep.all():
        log(f"{int((~keep).sum())} floating bits removed")
        mesh.update_faces(keep[label[mesh.faces[:, 0]]])
        mesh.remove_unreferenced_vertices()
    return mesh


def decimate(mesh: trimesh.Trimesh, target: int, fix_normals: bool, oriented: bool = False) -> trimesh.Trimesh:
    meshes = pymeshlab.MeshSet()
    meshes.add_mesh(pymeshlab.Mesh(mesh.vertices, mesh.faces))
    if len(mesh.faces) > target:
        if oriented:  # evens out the small steps of the rebuilt skin, which would attract triangles
            meshes.apply_coord_taubin_smoothing(stepsmoothnum=3)
        meshes.meshing_decimation_quadric_edge_collapse(
            targetfacenum=target, qualitythr=0.3, preservenormal=oriented, preservetopology=False,
            optimalplacement=True, planarquadric=not oriented, autoclean=True)
    else:
        log("The mesh is already below the target: only cleaned")
    if fix_normals:
        progress(85, "Fixing face direction…")
        meshes.meshing_re_orient_faces_by_geometry()
    result = meshes.current_mesh()
    return trimesh.Trimesh(result.vertex_matrix(), result.face_matrix(), process=False)


def main():
    try:
        data = json.loads(sys.stdin.readline())
        source = (data.get("input") or {}).get("filePath")
        if not source or not Path(source).is_file():
            raise FileNotFoundError(f"Connect a mesh to this node (file not found: {source})")
        params = data.get("params") or {}
        progress(5, "Loading mesh…")
        mesh = load(Path(source))
        log(f"Input: {len(mesh.faces)} triangles, {mixed_edges(mesh):.0%} of the edges join faces in opposite directions")
        detail = params.get("rebuild", "512")
        if detail != "no":
            from rebuild import rebuild
            progress(10, "Rebuilding the surface…")
            points, faces = np.array(mesh.vertices), np.array(mesh.faces)
            del mesh
            mesh = rebuild(points, faces, resolution=int(detail),
                           seal=int(params.get("seal", 3)),
                           opening=0.25 if params.get("hollow", "yes") != "no" else 0,
                           progress=lambda share: progress(round(10 + 45 * share), "Rebuilding the surface…"))
            log(f"Surface rebuilt without holes: {len(mesh.faces)} triangles")
        progress(56, "Removing floating bits…")
        mesh = drop_small_pieces(mesh, float(params.get("min_piece", 1.0)))
        progress(60, "Decimating…")
        # A rebuilt surface already points outwards.
        mesh = decimate(mesh, int(params.get("target_faces", 50000)),
                        detail == "no" and params.get("fix_normals", "yes") != "no", oriented=detail != "no")
        folder = Path(data.get("workspaceDir") or os.environ["WORKSPACE_DIR"]) / "Workflows"
        folder.mkdir(parents=True, exist_ok=True)
        output = folder / f"clean-decimate-{int(time.time() * 1000)}.glb"
        mesh.export(str(output))
        log(f"Output: {len(mesh.faces)} triangles")
        progress(100, "Done")
        emit({"type": "done", "result": {"filePath": str(output)}})
    except MemoryError:
        emit({"type": "error", "message": "Not enough RAM: lower Rebuild Surface, or generate the mesh with Remesh Resolution 512."})
    except Exception as error:
        emit({"type": "error", "message": str(error)})


if __name__ == "__main__":
    main()
