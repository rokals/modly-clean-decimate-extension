"""Rebuild a broken surface (holes, loose faces, inner walls, mixed face directions) as one closed skin.

The mesh is wrapped at a small distance, seen from outside only, then the wrap is pulled back onto the original surface.
"""
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes
from trimesh import Trimesh
from trimesh.remesh import subdivide_to_size
from trimesh.triangles import closest_point

CHUNK = 1_000_000
PULL = 0.7  # the rest keeps thin sheets (hair, cloth) thick enough for their two sides not to cross


class Surface:
    """Distance to a triangle soup whose triangles are all smaller than a voxel."""

    def __init__(self, triangles):
        self.triangles = triangles
        self.tree = cKDTree(triangles.mean(axis=1))

    def closest(self, points, neighbours=3):
        best, point = np.full(len(points), np.inf), points.copy()
        for start in range(0, len(points), CHUNK):
            part = slice(start, start + CHUNK)
            query = points[part]
            _, index = self.tree.query(query, k=min(neighbours, len(self.triangles)), workers=-1)
            for column in np.reshape(index, (len(query), -1)).T:
                found = closest_point(self.triangles[column], query)
                distance = np.linalg.norm(found - query, axis=1)
                better = distance < best[part]
                best[part] = np.where(better, distance, best[part])
                point[part] = np.where(better[:, None], found, point[part])
        return best, point


def ball(radius):
    grid = np.mgrid[-radius:radius + 1, -radius:radius + 1, -radius:radius + 1]
    return (grid ** 2).sum(0) <= (radius + 0.3) ** 2


def find_outside(occupied, seal):
    """Free voxels that belong to the outside.

    Growing the surface plugs the holes, which separates the outside from the cavities. Both then take back the free
    voxels at the same pace: narrow gaps (lips, hair) can only be reached from the outside, so they stay open, whereas
    in a hole the two meet, and the new skin passes there.
    """
    labels, _ = ndimage.label(~ndimage.binary_dilation(occupied, ball(seal)))
    side = np.where(labels == labels[0, 0, 0], 1, np.where(labels > 0, 2, 0)).astype(np.int8)
    del labels
    side[occupied] = 3
    steps = [n * sign for n in (side.shape[1] * side.shape[2], side.shape[2], 1) for sign in (1, -1)]
    free = side == 0
    fronts = {k: np.flatnonzero((side == k) & ndimage.binary_dilation(free)) for k in (1, 2)}
    del free
    flat = side.ravel()
    while len(fronts[1]) or len(fronts[2]):
        for k in (1, 2):
            found = []
            for step in steps:
                target = fronts[k] + step
                target = target[flat[target] == 0]  # the border of the grid is always outside: no overflow
                flat[target] = k
                found.append(target)
            fronts[k] = np.unique(np.concatenate(found))
    return side == 1


def rebuild(vertices, faces, resolution=512, seal=3, progress=lambda share: None) -> Trimesh:
    """resolution: voxels along the longest side. seal: holes up to about twice this many voxels are closed."""
    low, extent = vertices.min(0), np.ptp(vertices, axis=0)
    voxel = extent.max() / resolution
    margin = seal + 4
    origin = low - margin * voxel
    shape = np.ceil(extent / voxel).astype(int) + 2 * margin + 1
    if np.linalg.norm(vertices[faces] - vertices[np.roll(faces, 1, axis=1)], axis=2).max() > voxel:
        vertices, faces = subdivide_to_size(vertices, faces, voxel, max_iter=20)
    triangles = np.asarray(vertices[faces], np.float64)
    del vertices, faces
    progress(0.1)

    occupied = np.zeros(shape, bool)
    for points in (triangles.mean(1), *triangles.transpose(1, 0, 2)):
        occupied[tuple(np.round((points - origin) / voxel).astype(int).T)] = True
    outside = find_outside(occupied, seal)
    progress(0.3)

    gap = 0.9 * voxel
    # Only the triangles that face the outside matter: inner walls are left out.
    near = ndimage.binary_dilation(outside, ball(2))
    cell = np.round((triangles.mean(1) - origin) / voxel).astype(int)
    surface = Surface(triangles[near[tuple(cell.T)]])
    del triangles, cell
    field = np.where(outside, 2 * voxel, -2 * voxel).astype(np.float32)
    band = ndimage.binary_dilation(occupied, ball(2))
    band &= near
    band = np.argwhere(band).astype(np.int32)
    del near
    for start in range(0, len(band), CHUNK):
        part = tuple(band[start:start + CHUNK].T)
        distance, _ = surface.closest(band[start:start + CHUNK] * voxel + origin, 2)
        signed = np.where(outside[part] | occupied[part], distance, -distance)
        field[part] = np.clip(signed - gap, -2 * voxel, 2 * voxel)
    del band, occupied, outside
    progress(0.65)

    # Values too close to zero would make sliver triangles.
    small = np.abs(field) < 0.2 * voxel
    field[small] = np.where(field[small] < 0, -0.2, 0.2) * voxel
    del small
    points, skin, _, _ = marching_cubes(field, 0.0)
    del field
    mesh = Trimesh(points * voxel + origin, skin[:, ::-1], process=False)
    if mesh.volume < 0:
        mesh.invert()
    # Back onto the surface; over a plugged hole there is none, so step back by the same distance.
    points, normals = np.asarray(mesh.vertices), np.asarray(mesh.vertex_normals)
    distance, target = surface.closest(points)
    move = np.where((distance < 1.6 * gap)[:, None], (target - points) * PULL, -normals * gap * PULL)
    edges = mesh.edges_unique
    for _ in range(2):  # neighbours move together, so that the skin does not fold
        total, count = move.copy(), np.ones(len(points))
        for a, b in (edges.T, edges.T[::-1]):
            for axis in range(3):
                total[:, axis] += np.bincount(a, move[b, axis], len(points))
            count += np.bincount(a, minlength=len(points))
        move = total / count[:, None]
    mesh.vertices = points + move
    progress(1.0)
    return mesh
