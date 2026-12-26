"""Rebuild a broken surface (holes, loose faces, inner walls, mixed face directions) as one closed skin.

The mesh is wrapped at a small distance, seen from outside only, then the wrap is pulled back onto the original surface.
"""
import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes
from trimesh import Trimesh
from trimesh.remesh import subdivide_to_size
from trimesh.triangles import closest_point

CHUNK = 1_000_000
HIDDEN_DEPTH, HIDDEN_SIZE = 3, 100  # coarse voxels
HIDDEN_VIEWS = 4  # out of 98 directions
MAX_RINGS = 8
PASSAGE = 2.5  # coarse voxels
HOLLOW_DEPTH, HOLLOW_SIZE = 0.2, 0.01  # shares of the longest side and of the bounding box
SOLE_HEIGHT, SOLE_GAP = 0.09, 0.012  # shares of the height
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


def steps_of(shape):
    return [n * sign for n in (shape[1] * shape[2], shape[2], 1) for sign in (1, -1)]


def find_hollow(occupied, radius, longest, smallest):
    """Inside of a hollow body that opens outwards through a hole a ball of this radius cannot enter.

    A dent or the space between two strands of hair is shallow, seen from where the ball can go. A hollow body is deep and big.
    """
    wall = ndimage.distance_transform_edt(~occupied)
    labels, _ = ndimage.label(wall > radius)
    wide, passable = wall > PASSAGE, (wall > 1).ravel()
    del wall
    reach = ndimage.distance_transform_edt(labels != labels[0, 0, 0]) <= radius
    del labels
    # Number of steps from the ball to each free voxel.
    depth = np.where(occupied, -1, np.where(reach, 0, -2)).astype(np.int32)
    del reach
    flat, steps = depth.ravel(), steps_of(depth.shape)
    front, level = np.flatnonzero((depth == 0) & ndimage.binary_dilation(depth == -2)), 0
    while len(front):
        level += 1
        found = []
        for step in steps:
            target = front + step
            target = target[flat[target] == -2]
            flat[target] = level
            found.append(target)
        front = np.unique(np.concatenate(found))
    # Narrow passages do not count, or the space under the hair would belong to the head through some tiny hole.
    labels, count = ndimage.label((depth > radius) & wide)
    if not count:
        return np.zeros(occupied.shape, bool)
    index = np.arange(1, count + 1)
    deepest = ndimage.maximum(depth, labels, index)
    size = np.bincount(labels.ravel(), minlength=count + 1)[1:]
    hollow = np.isin(labels, index[(deepest >= longest * HOLLOW_DEPTH) & (size >= smallest)])
    # Back to the opening, always getting closer to the ball, so that the dents around it stay out. The smallest
    # holes are left to find_outside.
    marked, front = hollow.ravel(), np.flatnonzero(hollow & (depth <= radius + 1))
    while len(front):
        found = []
        for step in steps:
            target = front + step
            target = target[(flat[target] > 0) & (flat[target] < flat[front])
                            & passable[target] & ~marked[target]]
            marked[target] = True
            found.append(target)
        front = np.unique(np.concatenate(found))
    return hollow


def close_hollows(occupied, limit):
    """Insides of hollow bodies, for openings up to limit voxels wide. Works on a grid twice as coarse."""
    shape = [n + n % 2 for n in occupied.shape]
    padded = np.zeros(shape, bool)
    padded[tuple(slice(n) for n in occupied.shape)] = occupied
    coarse = padded.reshape(shape[0] // 2, 2, shape[1] // 2, 2, shape[2] // 2, 2).any(axis=(1, 3, 5))
    del padded
    margin = limit // 4 + 3
    coarse = np.pad(coarse, margin)
    hollow = np.zeros(coarse.shape, bool)
    longest, smallest = max(shape) / 2, np.prod(shape) / 8 * HOLLOW_SIZE
    radius = 4
    while radius <= limit // 4:
        hollow |= find_hollow(coarse | hollow, radius, longest, smallest)
        radius *= 2
    inner = hollow[margin:-margin, margin:-margin, margin:-margin]
    return inner.repeat(2, 0).repeat(2, 1).repeat(2, 2)[tuple(slice(n) for n in occupied.shape)]


def open_soles(occupied):
    """Inside of the feet that are open underneath: free voxels surrounded by walls, layer by layer, near the ground.

    A boot is too shallow for find_hollow, and seen from too many sides for hidden_air. Y is up.
    """
    layers = np.flatnonzero(occupied.any(axis=(0, 2)))
    height = layers[-1] - layers[0] + 1
    gap, result = max(1, round(SOLE_GAP * height)), np.zeros(occupied.shape, bool)
    for layer in range(layers[0], layers[0] + round(SOLE_HEIGHT * height)):
        walls = np.pad(occupied[:, layer], gap + 1)
        # The edge of a sole is wavy: gaps of twice this size do not open it.
        wide = ndimage.distance_transform_edt(~walls) <= gap
        full = ndimage.binary_fill_holes(wide)
        core = full & ~wide
        if not core.any():
            continue
        inside = (ndimage.distance_transform_edt(full) > gap) & ~walls
        labels, _ = ndimage.label(inside)
        kept = np.unique(labels[core])
        inside = np.isin(labels, kept[kept > 0])
        result[:, layer] = inside[gap + 1:-gap - 1, gap + 1:-gap - 1]
    return result


def find_outside(occupied, seal, hollow=None):
    """Free voxels that belong to the outside.

    Growing the surface plugs the holes, which separates the outside from the cavities. Both then take back the free
    voxels at the same pace: narrow gaps (lips, hair) can only be reached from the outside, so they stay open, whereas
    in a hole the two meet, and the new skin passes there.
    """
    blocked = ndimage.binary_dilation(occupied, ball(seal))
    if hollow is not None:
        blocked |= ndimage.binary_dilation(hollow, iterations=5)
    labels, _ = ndimage.label(~blocked)
    del blocked
    side = np.where(labels == labels[0, 0, 0], 1, np.where(labels > 0, 2, 0)).astype(np.int8)
    del labels
    if hollow is not None:
        side[hollow] = 2
    side[occupied] = 3
    steps = steps_of(side.shape)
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


def hidden_air(outside):
    """Outside voxels that can hardly be seen, deep between strands of hair or folds of cloth. Works on a coarser grid."""
    shape = [n + n % 2 for n in outside.shape]
    padded = np.ones(shape, bool)
    padded[tuple(slice(n) for n in outside.shape)] = outside
    blocks = padded.reshape(shape[0] // 2, 2, shape[1] // 2, 2, shape[2] // 2, 2).sum(axis=(1, 3, 5), dtype=np.uint8)
    air = np.pad(blocks >= 4, 2, constant_values=True)
    del padded, blocks
    seen = np.zeros(air.shape, np.uint8)
    steps = [np.array(step) for step in np.ndindex(5, 5, 5)]
    # Every direction made of steps of 0, 1 or 2 voxels, once each.
    steps = [step - 2 for step in steps if np.gcd.reduce(step - 2) == 1]
    for step in steps:
        axis = int(np.abs(step).argmax())
        # Light enters by one side and goes through the slices; it moves sideways by a whole voxel every one or two.
        light_air, light_seen = np.moveaxis(air, axis, 0), np.moveaxis(seen, axis, 0)
        side = [int(value) for number, value in enumerate(step) if number != axis]
        pace, order = abs(int(step[axis])), range(len(light_air))
        lit = np.ones(light_air.shape[1:], bool)
        for number, level in enumerate(order if step[axis] > 0 else reversed(order), 1):
            move = [value * number // pace - value * (number - 1) // pace for value in side]
            if any(move):
                moved = np.ones_like(lit)
                source = tuple(slice(max(0, -m), n - max(0, m)) for m, n in zip(move, lit.shape))
                target = tuple(slice(max(0, m), n - max(0, -m)) for m, n in zip(move, lit.shape))
                moved[target] = lit[source]
                lit = moved
            lit = lit & light_air[level]
            light_seen[level] += lit
    seen = seen >= HIDDEN_VIEWS
    # A shallow slit, such as a mouth, stays.
    hidden = air & ~ndimage.binary_dilation(seen, iterations=HIDDEN_DEPTH)
    labels, count = ndimage.label(hidden)
    if count:
        big = np.bincount(labels.ravel()) >= HIDDEN_SIZE
        big[0] = False
        hidden = ndimage.binary_dilation(big[labels], iterations=HIDDEN_DEPTH - 1) & air & ~seen
    hidden = hidden[2:-2, 2:-2, 2:-2]
    return hidden.repeat(2, 0).repeat(2, 1).repeat(2, 2)[tuple(slice(n) for n in outside.shape)] & outside


def smooth_plugs(points, edges, plug):
    """Rounds the skin over the plugged holes, as a continuation of what surrounds it, torn edges included."""
    if not plug.any():
        return points
    count = len(points)
    links = coo_matrix((np.ones(2 * len(edges)), (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]])),
                       (count, count)).tocsr()
    inner = np.flatnonzero(plug)
    pieces, labels = connected_components(links[inner][:, inner], directed=False)
    size = np.bincount(labels)
    # The wider the hole, the wider the band of torn edges that goes with it.
    rings = np.zeros(count, np.int32)
    rings[inner] = np.clip(np.sqrt(size[labels]) / 8, 1, MAX_RINGS).astype(int) + 1
    for _ in range(MAX_RINGS):
        spread = np.maximum.reduceat(rings[links.indices], links.indptr[:-1]) - 1
        rings = np.maximum(rings, spread)
    free = np.flatnonzero(rings > 0)
    near = np.flatnonzero((links @ (links @ (rings > 0).astype(float))) > 0)
    local = links[near][:, near]
    laplace = diags(1 / np.maximum(np.asarray(local.sum(axis=1)).ravel(), 1)) @ local - diags(np.ones(len(near)))
    rows = np.isin(near, np.flatnonzero((links @ (rings > 0).astype(float) + (rings > 0)) > 0))
    laplace = laplace.tocsr()[rows]
    moving = np.isin(near, free)
    part, fixed = laplace[:, moving], laplace[:, ~moving]
    result = points.copy()
    result[near[moving]] = spsolve((part.T @ part + 1e-9 * diags(np.ones(part.shape[1]))).tocsc(),
                                   -part.T @ (fixed @ points[near[~moving]]))
    return result


def rebuild(vertices, faces, resolution=512, seal=4, opening=0.25, progress=lambda share: None) -> Trimesh:
    """resolution: voxels along the longest side. seal: holes up to about twice this many voxels are closed.
    opening: widest hole closed when it leads into a hollow body, as a share of the longest side. 0 = leave them."""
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
    hollow = close_hollows(occupied, int(opening * resolution)) | open_soles(occupied) if opening else None
    outside = find_outside(occupied, seal, hollow)
    del hollow
    if opening:
        outside &= ~hidden_air(outside)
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
    mesh.vertices = smooth_plugs(points + move, edges, distance >= 1.6 * gap)
    progress(1.0)
    return mesh
