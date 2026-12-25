# Clean Decimate for Modly

A [Modly](https://github.com/lightningpixel/modly) process extension that reduces a dense AI mesh to the triangle count
you ask for, using MeshLab's quadric edge collapse. It runs on the CPU: no GPU, no model to download.

## Why

TRELLIS.2 meshes can come out with neighbouring faces pointing in opposite directions. A simplifier that relies on face
direction locks those areas and crushes everything else to reach its target. This node does not depend on it, and turns
the faces outwards at the end.

## Install

Modly > Models > *Install from GitHub*, with this repository's URL.

## Use

`Image -> Generate Mesh -> Clean Decimate -> Texture Mesh -> Add to Scene`
(connect the image to *Texture Mesh* too).

| Setting | |
|---|---|
| Target Triangles | 50000 to 100000 for a character, 5000 to 20000 for a prop. |
| Remove Floating Bits (%) | Removes loose pieces smaller than this share of the model's size. |
| Fix Face Direction | Turns every face outwards. |

## Limits

Very dense meshes need a lot of RAM: use Remesh Resolution 512 in *Generate Mesh*. Large flat faces keep the small waves
of the AI mesh, so furniture is better served by a real low-poly remesher.

## Tests

`python -m pytest tests`

## License

GPL-3.0, like [PyMeshLab](https://github.com/cnr-isti-vclab/PyMeshLab), which it uses.
