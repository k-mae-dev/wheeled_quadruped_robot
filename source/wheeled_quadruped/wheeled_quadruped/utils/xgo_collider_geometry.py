
from itertools import product

import torch


def rotate_vector(q, v):
    """Rotate vectors by XYZW quaternions."""

    q = q / torch.linalg.vector_norm(
        q,
        dim=-1,
        keepdim=True,
    ).clamp_min(1e-12)

    xyz = q[..., :3]
    w = q[..., 3:4]

    xyz, v = torch.broadcast_tensors(
        xyz, v
    )

    t = 2.0 * torch.cross(
        xyz, v, dim=-1
    )

    return (
        v
        + w * t
        + torch.cross(
            xyz, t, dim=-1
        )
    )


def load_collider_geometry(
    usd_path,
    body_names,
    device,
):
    """
    Read collider geometry in rigid-body local frames.

    Supported:
        Cube
        Cylinder
        Mesh with convexHull approximation

    All stored coordinates are in meters.
    """

    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(str(usd_path))

    if not stage:
        raise RuntimeError("Failed to open USD")

    meters_per_unit = (
        UsdGeom.GetStageMetersPerUnit(stage)
    )

    cache = UsdGeom.XformCache(
        Usd.TimeCode.Default()
    )

    colliders = []

    for prim in stage.Traverse():

        if not prim.HasAPI(
            UsdPhysics.CollisionAPI
        ):
            continue

        collision_api = (
            UsdPhysics.CollisionAPI(prim)
        )

        if (
            collision_api
            .GetCollisionEnabledAttr()
            .Get() is False
        ):
            continue

        # ================================
        # 1. Find owning rigid body
        # ================================

        body = prim

        while body.IsValid():

            if body.HasAPI(
                UsdPhysics.RigidBodyAPI
            ):
                break

            body = body.GetParent()

        if not body.IsValid():

            raise RuntimeError(
                f"No rigid body: {prim.GetPath()}"
            )

        body_name = body.GetName()

        if body_name not in body_names:

            raise RuntimeError(
                f"Unknown rigid body: {body_name}"
            )

        body_id = body_names.index(
            body_name
        )

        # ================================
        # 2. Collider-to-body transform
        # ================================

        collider_world = (
            cache.GetLocalToWorldTransform(prim)
        )

        body_world = (
            cache.GetLocalToWorldTransform(body)
        )

        # USD uses row-vector transforms.
        collider_to_body = (
            collider_world
            * body_world.GetInverse()
        )

        def transform_points(points):

            values = []

            for point in points:

                transformed = (
                    collider_to_body.Transform(
                        Gf.Vec3d(
                            float(point[0]),
                            float(point[1]),
                            float(point[2]),
                        )
                    )
                )

                values.append([
                    float(transformed[0])
                    * meters_per_unit,

                    float(transformed[1])
                    * meters_per_unit,

                    float(transformed[2])
                    * meters_per_unit,
                ])

            return torch.tensor(
                values,
                dtype=torch.float64,
                device=device,
            )

        entry = {
            "name": str(prim.GetPath()),
            "body_name": body_name,
            "body_id": body_id,
        }

        # ================================
        # 3. Cube
        # ================================

        if prim.IsA(UsdGeom.Cube):

            cube = UsdGeom.Cube(prim)

            half_size = (
                float(cube.GetSizeAttr().Get())
                / 2.0
            )

            corners = list(product(
                [-half_size, half_size],
                repeat=3,
            ))

            entry["type"] = "points"

            entry["points"] = (
                transform_points(corners)
            )

        # ================================
        # 4. Cylinder
        # ================================

        elif prim.IsA(UsdGeom.Cylinder):

            cylinder = UsdGeom.Cylinder(prim)

            radius = float(
                cylinder.GetRadiusAttr().Get()
            )

            half_height = float(
                cylinder.GetHeightAttr().Get()
            ) / 2.0

            axis_name = str(
                cylinder.GetAxisAttr().Get()
            )

            axis_index = {
                "X": 0,
                "Y": 1,
                "Z": 2,
            }[axis_name]

            radial_indices = [
                i
                for i in range(3)
                if i != axis_index
            ]

            axial = [0.0, 0.0, 0.0]
            radial1 = [0.0, 0.0, 0.0]
            radial2 = [0.0, 0.0, 0.0]

            axial[axis_index] = half_height

            radial1[
                radial_indices[0]
            ] = radius

            radial2[
                radial_indices[1]
            ] = radius

            points = transform_points([
                [0.0, 0.0, 0.0],
                axial,
                radial1,
                radial2,
            ])

            center = points[0]

            entry["type"] = "cylinder"

            entry["center"] = center

            entry["axial"] = (
                points[1] - center
            )

            entry["radial1"] = (
                points[2] - center
            )

            entry["radial2"] = (
                points[3] - center
            )

        # ================================
        # 5. Convex hull mesh
        # ================================

        elif prim.IsA(UsdGeom.Mesh):

            mesh_api = (
                UsdPhysics.MeshCollisionAPI(prim)
            )

            approximation = (
                mesh_api
                .GetApproximationAttr()
                .Get()
            )

            if approximation != "convexHull":

                raise RuntimeError(
                    f"Unsupported mesh approximation: "
                    f"{prim.GetPath()} "
                    f"{approximation}"
                )

            mesh = UsdGeom.Mesh(prim)

            points = mesh.GetPointsAttr().Get()

            if points is None or len(points) == 0:

                raise RuntimeError(
                    f"Empty collider mesh: "
                    f"{prim.GetPath()}"
                )

            entry["type"] = "points"

            entry["points"] = (
                transform_points(points)
            )

        else:

            raise RuntimeError(
                f"Unsupported collider type: "
                f"{prim.GetPath()}"
            )

        colliders.append(entry)

    return colliders


def measure_collider_min_z(
    body_pose,
    colliders,
):
    """
    body_pose:
        Shape (num_envs, num_bodies, 7)
        Position + XYZW quaternion.

    Returns:
        min_z:
            Shape (num_envs,)

        collider_z:
            Shape (num_envs, num_colliders)
    """

    body_pose = body_pose.to(
        dtype=torch.float64
    )

    min_values = []

    for collider in colliders:

        body_id = collider["body_id"]

        pos = body_pose[:, body_id, :3]

        quat = body_pose[:, body_id, 3:7]

        # ================================
        # Cube or convex hull
        # ================================

        if collider["type"] == "points":

            points = collider["points"]

            world_points = (
                pos[:, None, :]
                + rotate_vector(
                    quat[:, None, :],
                    points[None, :, :],
                )
            )

            min_z = (
                world_points[..., 2]
                .amin(dim=-1)
            )

        # ================================
        # Cylinder
        # ================================

        elif collider["type"] == "cylinder":

            center = (
                pos
                + rotate_vector(
                    quat,
                    collider["center"],
                )
            )

            axial = rotate_vector(
                quat,
                collider["axial"],
            )

            radial1 = rotate_vector(
                quat,
                collider["radial1"],
            )

            radial2 = rotate_vector(
                quat,
                collider["radial2"],
            )

            axial_extent = (
                axial[..., 2].abs()
            )

            radial_extent = torch.sqrt(
                radial1[..., 2].square()
                + radial2[..., 2].square()
            )

            min_z = (
                center[..., 2]
                - axial_extent
                - radial_extent
            )

        else:

            raise RuntimeError(
                "Invalid collider geometry"
            )

        min_values.append(min_z)

    if not min_values:
        raise RuntimeError("No colliders")

    collider_z = torch.stack(
        min_values,
        dim=-1,
    )

    if not torch.isfinite(
        collider_z
    ).all().item():

        raise RuntimeError(
            "Non-finite collider height"
        )

    return (
        collider_z.amin(dim=-1),
        collider_z,
    )
