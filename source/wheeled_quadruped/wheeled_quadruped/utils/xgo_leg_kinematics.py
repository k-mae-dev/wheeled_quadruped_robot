
import torch


def rotate_y_xz(vector, angle):
    """Rotate XZ vectors around the positive Y axis."""

    x = vector[..., 0]
    z = vector[..., 1]

    cos_q = torch.cos(angle)
    sin_q = torch.sin(angle)

    return torch.stack(
        [
            cos_q * x + sin_q * z,
            -sin_q * x + cos_q * z,
        ],
        dim=-1,
    )


def cross_2d(a, b):
    """Signed 2D cross product in the XZ plane."""

    return (
        a[..., 0] * b[..., 1]
        - a[..., 1] * b[..., 0]
    )


def signed_angle_y(a, b):
    """Signed angle from a to b around positive Y."""

    dot = (a * b).sum(dim=-1)

    cross_y = -cross_2d(a, b)

    return torch.atan2(
        cross_y,
        dot,
    )


def wrap_angle(angle):
    """Wrap angles to [-pi, pi]."""

    return torch.atan2(
        torch.sin(angle),
        torch.cos(angle),
    )


class FourBarLegKinematics:

    def __init__(self, anchors_xz):
        """
        anchors_xz: Tensor of shape (4, 2)
        ordered as J1, J2, J3, J4.

        Coordinates are in meters.
        All reference joint angles must be zero.
        All joint axes must point along positive Y.
        """

        anchors = anchors_xz.to(
            dtype=torch.float64
        ).clone()

        if anchors.shape != (4, 2):
            raise ValueError(
                "Expected anchors shape (4, 2)"
            )

        if not torch.isfinite(anchors).all().item():
            raise ValueError("Invalid anchor coordinates")

        self.a0 = anchors[0]
        self.b0 = anchors[1]
        self.c0 = anchors[2]
        self.d0 = anchors[3]

        self.driver_vector = self.c0 - self.a0
        self.follower_vector = self.d0 - self.b0
        self.wheel_link_vector = self.d0 - self.c0

        self.driver_length = torch.linalg.vector_norm(
            self.driver_vector
        )

        self.follower_length = torch.linalg.vector_norm(
            self.follower_vector
        )

        self.wheel_link_length = torch.linalg.vector_norm(
            self.wheel_link_vector
        )

        if any(
            length.item() <= 1e-9
            for length in (
                self.driver_length,
                self.follower_length,
                self.wheel_link_length,
            )
        ):
            raise ValueError("Invalid link length")

        # Determine the reference assembly branch.
        branch_value = cross_2d(
            self.b0 - self.c0,
            self.d0 - self.c0,
        )

        if abs(branch_value.item()) < 1e-12:
            raise ValueError(
                "Reference configuration is singular"
            )

        self.branch_sign = torch.sign(
            branch_value
        )

    def solve(self, q1):
        """
        q1: Tensor of shape (...,)
            J1 angles in radians.

        Returns:
            q2: dependent J2 angles
            q3: dependent J3 angles
            c:  J3 coordinates in XZ
            d:  J4 coordinates in XZ
        """

        q1 = q1.to(
            device=self.a0.device,
            dtype=torch.float64,
        )

        if not torch.isfinite(q1).all().item():
            raise ValueError("Invalid J1 angles")

        # ================================
        # 1. Calculate J3 position
        # ================================

        c = self.a0 + rotate_y_xz(
            self.driver_vector,
            q1,
        )

        # ================================
        # 2. Calculate circle intersection
        # ================================

        center_vector = self.b0 - c

        distance = torch.linalg.vector_norm(
            center_vector,
            dim=-1,
        )

        r1 = self.wheel_link_length
        r2 = self.follower_length

        eps = 1e-9

        invalid = (
            (distance <= eps)
            | (distance >= r1 + r2 - eps)
            | (distance <= (r1 - r2).abs() + eps)
        )

        if invalid.any().item():
            raise ValueError(
                "No non-singular four-bar solution"
            )

        direction = (
            center_vector
            / distance.unsqueeze(-1)
        )

        perpendicular = torch.stack(
            [
                -direction[..., 1],
                direction[..., 0],
            ],
            dim=-1,
        )

        a = (
            r1.square()
            - r2.square()
            + distance.square()
        ) / (2.0 * distance)

        h_squared = (
            r1.square() - a.square()
        )

        if (h_squared <= eps**2).any().item():
            raise ValueError(
                "Four-bar configuration is singular"
            )

        h = torch.sqrt(h_squared)

        d = (
            c
            + a.unsqueeze(-1) * direction
            + self.branch_sign
            * h.unsqueeze(-1)
            * perpendicular
        )

        # ================================
        # 3. Calculate dependent angles
        # ================================

        q2 = signed_angle_y(
            self.follower_vector,
            d - self.b0,
        )

        wheel_link_angle = signed_angle_y(
            self.wheel_link_vector,
            d - c,
        )

        q3 = wrap_angle(
            wheel_link_angle - q1
        )

        return q2, q3, c, d

    def closure_error(self, q1, q2, q3):
        """
        Calculate closure residual independently
        from the two kinematic paths.

        Returns error in meters.
        """

        q1 = q1.to(self.a0)
        q2 = q2.to(self.a0)
        q3 = q3.to(self.a0)

        c = self.a0 + rotate_y_xz(
            self.driver_vector,
            q1,
        )

        d_from_follower = (
            self.b0
            + rotate_y_xz(
                self.follower_vector,
                q2,
            )
        )

        d_from_driver = (
            c
            + rotate_y_xz(
                self.wheel_link_vector,
                q1 + q3,
            )
        )

        return torch.linalg.vector_norm(
            d_from_follower - d_from_driver,
            dim=-1,
        )
