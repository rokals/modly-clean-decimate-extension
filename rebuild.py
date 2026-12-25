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
    progress(0.1)

    occupied = np.zeros(shape, bool)
    for points in (triangles.mean(1), *triangles.transpose(1, 0, 2)):
        occupied[tuple(np.round((points - origin) / voxel).astype(int).T)] = True
    # Outside = what is reachable once the holes are plugged by growing the surface.
    labels, _ = ndimage.label(~ndimage.binary_dilation(occupied, ball(seal)))
    outside = labels == labels[0, 0, 0]
    del labels
    inside = ~ndimage.binary_dilation(outside, ball(seal))
    progress(0.35)

    gap = 0.9 * voxel
    field = np.where(inside, -2 * voxel, 2 * voxel).astype(np.float32)
    band = np.argwhere(ndimage.binary_dilation(occupied, ball(2)))
    surface = Surface(triangles)
    distance, _ = surface.closest(band * voxel + origin, 2)
    signed = np.where(inside[tuple(band.T)], -distance, distance)
    field[tuple(band.T)] = np.clip(signed - gap, -2 * voxel, 2 * voxel)
    progress(0.65)

    points, skin, _, _ = marching_cubes(field, 0.0)
    del field, occupied, outside, inside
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
