# Clean Decimate for Modly

A [Modly](https://github.com/lightningpixel/modly) process extension that reduces a dense AI mesh to the triangle count
you ask for, using MeshLab's quadric edge collapse. It runs on the CPU: no GPU, no model to download.

## Why

TRELLIS.2 meshes can come out with neighbouring faces pointing in opposite directions. A simplifier that relies on face
direction locks those areas and crushes everything else to reach its target. This node does not depend on it, and turns
the faces outwards.

The surface can also be full of small holes, with a second wall inside. The node first rebuilds one closed
skin, then decimates it. Narrow gaps that lead nowhere inside (lips, strands of hair) stay open.

## Install

Modly > Models > *Install from GitHub*, with this repository's URL.

## Use

`Image -> Generate Mesh -> Clean Decimate -> Texture Mesh -> Add to Scene`
(connect the image to *Texture Mesh* too).

| Setting | |
|---|---|
| Target Triangles | 50000 to 100000 for a character, 5000 to 20000 for a prop. |
| Rebuild Surface | Remakes one closed skin: no holes, no inner walls, no reversed faces. |
| Hole Size | Raise it if holes remain. Too high, it fills real gaps. |
| Close Hollow Bodies | AI characters often have no soles, or hollow boots: the empty inside then takes up to a third of the triangles. The closed soles are smoothed, and gaps no one can see, deep in the hair, are filled. Choose *No* for a house, a bottle or anything whose inside must stay. |
| Remove Floating Bits (%) | Removes loose pieces smaller than this share of the model's size. |
| Fix Face Direction | Only used when Rebuild Surface is off. |

## Limits

A mesh of 7.5 million triangles needs about 6 GB of RAM and two minutes. Large flat faces keep the small waves
of the AI mesh, so furniture is better served by a real low-poly remesher.

## Tests

`python -m pytest tests`

## License

GPL-3.0, like [PyMeshLab](https://github.com/cnr-isti-vclab/PyMeshLab), which it uses.
