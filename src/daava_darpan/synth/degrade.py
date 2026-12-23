"""Simulate phone-photo artifacts on rendered pages.

Real phone photos of printouts are the main photo condition; this module is only a stand-in.
"""

from __future__ import annotations

import io
import random

from PIL import Image, ImageChops, ImageFilter

DESK_FILL = (234, 230, 224)


def _solve_8x8(matrix: list[list[float]], rhs: list[float]) -> list[float]:
    """Solve an 8x8 linear system with partial pivoting (pure stdlib)."""
    n = 8
    aug = [row[:] + [rhs[i]] for i, row in enumerate(matrix)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        aug[col], aug[pivot] = aug[pivot], aug[col]
        denom = aug[col][col]
        if abs(denom) < 1e-12:
            raise ValueError("singular perspective transform matrix")
        for r in range(col + 1, n):
            factor = aug[r][col] / denom
            for c in range(col, n + 1):
                aug[r][c] -= factor * aug[col][c]

    sol = [0.0] * n
    for r in range(n - 1, -1, -1):
        s = aug[r][n] - sum(aug[r][c] * sol[c] for c in range(r + 1, n))
        sol[r] = s / aug[r][r]
    return sol


def _perspective_coeffs(
    dst_pts: list[tuple[float, float]],
    src_pts: list[tuple[float, float]],
) -> tuple[float, ...]:
    """Compute Pillow PERSPECTIVE coefficients mapping destination -> source."""
    matrix: list[list[float]] = []
    rhs: list[float] = []
    for (dx, dy), (sx, sy) in zip(dst_pts, src_pts, strict=True):
        matrix.append([dx, dy, 1.0, 0.0, 0.0, 0.0, -sx * dx, -sx * dy])
        rhs.append(sx)
        matrix.append([0.0, 0.0, 0.0, dx, dy, 1.0, -sy * dx, -sy * dy])
        rhs.append(sy)
    return tuple(_solve_8x8(matrix, rhs))


def _lighting_gradient(size: tuple[int, int], rng: random.Random) -> Image.Image:
    """Create a smooth uneven indoor lighting multiplier map."""
    gw, gh = 64, 90
    # Random light direction across the page plus subtle warm/cool cast.
    lx = rng.uniform(0.0, 1.0)
    ly = rng.uniform(0.0, 1.0)
    strength = rng.uniform(0.10, 0.20)
    tint = (rng.uniform(0.97, 1.0), rng.uniform(0.97, 1.0), rng.uniform(0.94, 0.99))

    pixels: list[tuple[int, int, int]] = []
    for py in range(gh):
        ny = py / (gh - 1)
        for px in range(gw):
            nx = px / (gw - 1)
            dist = ((nx - lx) ** 2 + (ny - ly) ** 2) ** 0.5 / 1.4142
            shade = max(0.76, min(1.0, 1.0 - strength * dist))
            pixels.append(
                (
                    int(round(255 * shade * tint[0])),
                    int(round(255 * shade * tint[1])),
                    int(round(255 * shade * tint[2])),
                )
            )
    low = Image.new("RGB", (gw, gh))
    low.putdata(pixels)
    return low.resize(size, resample=Image.Resampling.BILINEAR)


def simulate_photo(img: Image.Image, rng: random.Random) -> Image.Image:
    """Apply mild rotation, perspective tilt, uneven lighting, blur, and JPEG compression."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    if w <= 0 or h <= 0:
        raise ValueError("image dimensions must be positive")

    # 1. Mild rotation within [-4, 4] degrees.
    angle = rng.uniform(0.8, 4.0) * rng.choice((-1.0, 1.0))
    out = rgb.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=DESK_FILL)

    # 2. Mild perspective tilt (corners shifted <= 2.5% so margins stay inside frame).
    dx_max, dy_max = w * 0.025, h * 0.022
    src_quad = [(0.0, 0.0), (float(w), 0.0), (float(w), float(h)), (0.0, float(h))]
    dst_quad = [
        (rng.uniform(0.0, dx_max), rng.uniform(0.0, dy_max)),
        (w - rng.uniform(0.0, dx_max), rng.uniform(0.0, dy_max)),
        (w - rng.uniform(0.0, dx_max), h - rng.uniform(0.0, dy_max)),
        (rng.uniform(0.0, dx_max), h - rng.uniform(0.0, dy_max)),
    ]
    coeffs = _perspective_coeffs(dst_quad, src_quad)
    out = out.transform(
        (w, h),
        Image.Transform.PERSPECTIVE,
        coeffs,
        resample=Image.Resampling.BICUBIC,
        fillcolor=DESK_FILL,
    )

    # 3. Uneven lighting gradient.
    out = ImageChops.multiply(out, _lighting_gradient((w, h), rng))

    # 4. Slight camera focus softness.
    out = out.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.4, 0.85)))

    # 5. JPEG re-encode at quality 60-80 to bake compression artifacts into the returned image.
    buf = io.BytesIO()
    quality = rng.randint(60, 80)
    out.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    with Image.open(buf) as decoded:
        return decoded.convert("RGB").copy()
