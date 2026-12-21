"""Render one procedural UV triangle and check clipping and radiometric invariants."""

import numpy as np

from rectangle import (conductor_response, face_mass, peak_mask, rectangle_contour,
                       refine_faces, shade_faces, texel_faces)


def main():
    view = (0, 0, 1)
    contour = rectangle_contour((0, 0, 2), (.5, 0, 0), (0, .25, 0), view)
    uv = np.array([[0., 0.], [1., 0.], [0., 1.]])
    p = np.array([[-.3, -.2], [.4, -.2], [-.3, .45]])
    center, extent = (.4, .4), (.5, .5)
    mass, mean = face_mass(uv, p, contour, center, extent)
    assert mass > 0
    reverse_mass, reverse_mean = face_mass(uv[::-1], p[::-1], contour, center, extent)
    np.testing.assert_allclose([mass, *mean], [reverse_mass, *reverse_mean], atol=1e-12)
    assert face_mass(uv, p, contour, (3, 3), extent)[0] == 0
    assert face_mass(uv, np.full((3, 2), .4), contour, center, extent)[0] == 0

    # Entire face maps to the center of the light. Its analytic UV area is 1/2,
    # and placing the pixel at its centroid gives K(centroid) = 4.5/pi.
    flat_mass, normal = face_mass(uv, np.zeros((3, 2)), contour, uv.mean(axis=0), (1, 1))
    np.testing.assert_allclose(flat_mass, .5 * 4.5 / np.pi)
    np.testing.assert_allclose(normal, 0)
    eta, k = np.array([1.4, .9, .6]), np.array([4., 3., 2.])
    np.testing.assert_allclose(conductor_response(normal, view, eta, k, .1),
                               ((eta - 1)**2 + k**2) / ((eta + 1)**2 + k**2))

    # A rotated UV chart with nonzero off-diagonal coefficients exercises
    # half-plane pullback. The overlap here is a square of known area.
    square = (np.array([[-.1, -.1], [.1, -.1], [.1, .1], [-.1, .1]]), np.zeros(2))
    rotated = np.column_stack((uv[:, 1], -uv[:, 0])) * .2
    cut_mass, cut_mean = face_mass(uv, rotated, square, (.25, .25), (1, 1))
    # The four corners of [0,.5]^2 lie on or inside the original UV triangle.
    np.testing.assert_allclose(cut_mass, .25 * 4.5 / np.pi)
    np.testing.assert_allclose(cut_mean, [.05, -.05])

    rgb = shade_faces([(uv, p)], view, contour, center, extent, (1, 1, 1), eta, k, .1)
    np.testing.assert_allclose(rgb, mass * conductor_response(mean, view, eta, k, .1))
    print(f"Six-chord area light: mass={mass:.9f}, linear RGB={rgb}")

    # Equal masses of opposite normals merge at p = 0. A wide contour
    # crossing the reflection horizon must instead use per-face optics.
    faces = [(uv, np.tile([x, 0], (3, 1))) for x in (-.08, .08)]
    material = (uv.mean(axis=0), (1, 1), 1, eta, k, .1)
    merged = shade_faces(faces, view, square, *material)
    np.testing.assert_allclose(merged, 2*flat_mass*conductor_response(normal, view, eta, k, .1))
    unsafe = (8*square[0], square[1])
    np.testing.assert_allclose(shade_faces(faces, view, unsafe, *material),
                               shade_faces(faces, view, unsafe, *material, merge=False))

    repaired = list(texel_faces(np.zeros((2, 2, 2)), 1, 1))
    for _, face in repaired:
        assert abs(np.linalg.det(face[1:]-face[0])) > 9.99e-7
    # In FP32 this face crosses the regularization threshold if measured from a instead of c.
    near = np.array([[[0, 0], [.1, .1]], [[.11, .11001], [0, .1]]], dtype=np.float32)
    _, lower = next(texel_faces(near, 0, 0))
    np.testing.assert_allclose(lower.mean(axis=0), near[0, 1], atol=1e-8)
    image = [[.05, 0., .3, 0., .1], [0., 0., 0., 0., .1001]]
    np.testing.assert_array_equal(peak_mask(image), [[1, 0, 0, 0, 1], [0, 0, 0, 0, 1]])
    assert peak_mask(image, peak_height=True)[0, 2]

    # For v = +Z, d(omega) = 4 dp. With p = UV and a nearly constant
    # Gaussian, a perfectly reflecting metal recovers a quarter solid angle.
    tri = np.array([[-.55, -.4], [.55, -.4], [0., .6]])
    extent = np.array([1e4, 1e4])
    exact = np.arctan(.5*.25/(2*np.sqrt(4 + .5**2 + .25**2)))
    for sign in [-1, 1]:
        refined = refine_faces([(tri, tri)], view, (0, 0, 2), (.5*sign, 0, 0),
                               (0, .25, 0), (0, 0), extent, 1., 0., 1., 0.)
        area = refined * (np.pi * np.prod(extent) / 4.5)
        np.testing.assert_allclose(area, exact, rtol=2e-7)
    print(f"Refined area {area[0]:.9f}, analytic quarter solid angle {exact:.9f}")


if __name__ == "__main__":
    main()
