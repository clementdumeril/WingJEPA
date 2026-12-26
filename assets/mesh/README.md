# Aircraft mesh

`advanced_plane.obj` is the visual of PX4's `advanced_plane` Gazebo model, used by `scripts/render_sitl.py`.

Source: `models/advanced_plane/model.sdf` and the Collada meshes of `models/rc_cessna/meshes/` in
[PX4-gazebo-models](https://github.com/PX4/PX4-gazebo-models), BSD-3-Clause, see [LICENSE](LICENSE).

Changes from the originals:

- converted to OBJ, one object per moving part, in the `base_link` frame (metres, x forward, y left, z up) with the
  poses and scales of `model.sdf`;
- triangles that cannot be seen from outside removed (10,863 to 5,166);
- propeller (`iris_prop_ccw.dae`) decimated from 3,839 to 829 triangles.
