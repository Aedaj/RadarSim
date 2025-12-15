import numpy as np
import trimesh
import matplotlib.pyplot as plt

from pyradarx.scenes.mesh_raytrace import simulate_reflectivity_map

def main():
    # Build a toy scene: a box on a ground plane
    box = trimesh.creation.box(extents=[10, 20, 30])
    box.apply_translation([30, 0, 15])

    ground = trimesh.creation.box(extents=[200, 200, 1])
    ground.apply_translation([0, 0, -0.5])

    mesh = trimesh.util.concatenate([box, ground])

    # Camera / sensor geometry
    cam_origin = np.array([0.0, -150.0, 60.0])  # somewhere off to the side
    cam_dir = np.array([0.2, 1.0, -0.2])        # pointing roughly toward scene
    cam_dir = cam_dir/np.linalg.norm(cam_dir)

    # construct orthonormal basis
    up = np.array([0.0, 0.0, 1.0])
    cam_u = np.cross(up, cam_dir); cam_u /= np.linalg.norm(cam_u)
    cam_v = np.cross(cam_dir, cam_u); cam_v /= np.linalg.norm(cam_v)

    out = simulate_reflectivity_map(mesh, cam_origin, cam_dir, cam_u, cam_v,
                                    fov_u_m=120, fov_v_m=120, nu=400, nv=400,
                                    max_bounce=3)

    layers = out["layers"]
    u = out["meta"]["u_axis_m"]
    r = out["meta"]["r_axis_m"]

    plt.figure(figsize=(10,4))
    for i, b in enumerate(sorted(layers.keys())):
        plt.subplot(1, len(layers), i+1)
        plt.imshow(20*np.log10(layers[b] + 1e-12),
                   extent=[u.min(), u.max(), r.max(), r.min()],
                   aspect='auto')
        plt.title(f"Bounce {b}")
        plt.xlabel("azimuth u [m]")
        if i==0: plt.ylabel("slant range [m]")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
