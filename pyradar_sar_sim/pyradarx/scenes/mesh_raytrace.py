from __future__ import annotations
import numpy as np
import trimesh

def _reflect(d, n):
    return d - 2.0*np.dot(d, n)*n

def _moller_trumbore_first_hit(origin: np.ndarray, direction: np.ndarray,
                               tri: np.ndarray, tri_normals: np.ndarray,
                               eps: float = 1e-9):
    """Brute-force first intersection against all triangles using Möller–Trumbore.

    Returns: (hit_point, hit_normal, hit_t, tri_index) or (None, None, inf, -1)
    """
    o = origin.astype(np.float64)
    d = direction.astype(np.float64)
    v0 = tri[:,0,:]
    v1 = tri[:,1,:]
    v2 = tri[:,2,:]
    e1 = v1 - v0
    e2 = v2 - v0

    pvec = np.cross(d, e2)                  # (ntri,3)
    det = np.einsum('ij,ij->i', e1, pvec)   # (ntri,)

    # If det is near zero -> parallel
    mask = np.abs(det) > eps
    if not np.any(mask):
        return None, None, np.inf, -1

    inv_det = np.zeros_like(det)
    inv_det[mask] = 1.0 / det[mask]

    tvec = o - v0
    u = np.einsum('ij,ij->i', tvec, pvec) * inv_det
    mask_u = mask & (u >= 0.0) & (u <= 1.0)

    qvec = np.cross(tvec, e1)
    v = np.einsum('j,ij->i', d, qvec) * inv_det
    mask_v = mask_u & (v >= 0.0) & (u + v <= 1.0)

    t = np.einsum('ij,ij->i', e2, qvec) * inv_det
    mask_t = mask_v & (t > eps)

    if not np.any(mask_t):
        return None, None, np.inf, -1

    t_hit = np.min(t[mask_t])
    idx = np.where(mask_t & (t == t_hit))[0][0]
    p_hit = o + t_hit * d
    n_hit = tri_normals[idx]
    n_norm = np.linalg.norm(n_hit)
    if n_norm > 0:
        n_hit = n_hit / n_norm
    return p_hit, n_hit, float(t_hit), int(idx)

def simulate_reflectivity_map(mesh: trimesh.Trimesh,
                              cam_origin_m: np.ndarray,
                              cam_dir_m: np.ndarray,
                              cam_u_m: np.ndarray,
                              cam_v_m: np.ndarray,
                              fov_u_m: float,
                              fov_v_m: float,
                              nu: int,
                              nv: int,
                              max_bounce: int = 3,
                              weight_thresh: float = 1e-3,
                              kd: float = 0.2,
                              ks: float = 0.8,
                              b: float = 1.0,
                              roughness: float = 0.25,
                              reflectivity: float = 0.7,
                              out_res_u: int | None = None,
                              out_res_r: int | None = None):
    """Geometry-first reflectivity-map simulator (brute-force ray/triangle) inspired by Auer/Hinz/Bamler.

    NOTE: This version avoids optional deps like `rtree`/Embree by brute-forcing intersections.
    It's fine for small toy scenes and algorithm development. For big city models, use Sionna RT.

    Returns dict:
        layers[bounce] -> 2D intensity grid
        meta: axes arrays etc.
    """
    cam_dir = np.asarray(cam_dir_m, float); cam_dir /= np.linalg.norm(cam_dir)
    cam_u = np.asarray(cam_u_m, float); cam_u /= np.linalg.norm(cam_u)
    cam_v = np.asarray(cam_v_m, float); cam_v /= np.linalg.norm(cam_v)
    cam_origin_m = np.asarray(cam_origin_m, float)

    # image plane spans [-fov/2, +fov/2]
    u_coords = (np.arange(nu) - (nu-1)/2) * (fov_u_m/nu)
    v_coords = (np.arange(nv) - (nv-1)/2) * (fov_v_m/nv)

    tri = np.asarray(mesh.triangles, dtype=np.float64)
    tri_normals = np.asarray(mesh.face_normals, dtype=np.float64)

    # light/view directions (monostatic-ish approximation)
    L = -cam_dir
    V = -cam_dir
    H = L + V
    H /= np.linalg.norm(H)

    contrib_u = []
    contrib_r = []
    contrib_I = []
    contrib_b = []

    for iv, vv in enumerate(v_coords):
        for iu, uu in enumerate(u_coords):
            o = cam_origin_m + uu*cam_u + vv*cam_v
            d = cam_dir.copy()
            weight = 1.0
            bounce = 1
            path_lengths = []

            while bounce <= max_bounce and weight >= weight_thresh:
                p_hit, n_hit, t_hit, tri_idx = _moller_trumbore_first_hit(o, d, tri, tri_normals)
                if tri_idx < 0:
                    break
                # segment length is t_hit since d unit
                path_lengths.append(t_hit)

                ndotl = max(0.0, float(np.dot(n_hit, L)))
                ndoth = max(0.0, float(np.dot(n_hit, H)))
                Id = kd * (ndotl**b)
                Is = ks * (ndoth**(1.0/max(roughness, 1e-6)))
                I = weight * (Id + Is)

                # Auer-style slant range coord estimate: (sum path lengths + depth_to_plane)/2
                depth = float(np.dot(p_hit - cam_origin_m, cam_dir))
                r_to_plane = abs(depth)
                slant_r = 0.5 * (sum(path_lengths) + r_to_plane)

                contrib_u.append(uu)
                contrib_r.append(slant_r)
                contrib_I.append(I)
                contrib_b.append(bounce)

                # next bounce
                d = _reflect(d, n_hit)
                d /= np.linalg.norm(d) + 1e-12
                o = p_hit + 1e-6 * d
                weight *= reflectivity
                bounce += 1

    contrib_u = np.asarray(contrib_u)
    contrib_r = np.asarray(contrib_r)
    contrib_I = np.asarray(contrib_I)
    contrib_b = np.asarray(contrib_b, int)

    if contrib_u.size == 0:
        raise RuntimeError("No intersections found. Check geometry/camera direction/FOV.")

    out_res_u = out_res_u or nu
    out_res_r = out_res_r or nv

    u_min, u_max = u_coords.min(), u_coords.max()
    r_min, r_max = np.percentile(contrib_r, 1), np.percentile(contrib_r, 99)

    u_axis = np.linspace(u_min, u_max, out_res_u)
    r_axis = np.linspace(r_min, r_max, out_res_r)

    layers = {blevel: np.zeros((out_res_r, out_res_u), dtype=float) for blevel in range(1, max_bounce+1)}

    ui = np.clip(np.searchsorted(u_axis, contrib_u) - 1, 0, out_res_u-1)
    ri = np.clip(np.searchsorted(r_axis, contrib_r) - 1, 0, out_res_r-1)

    for k in range(contrib_u.size):
        layers[int(contrib_b[k])][ri[k], ui[k]] += float(contrib_I[k])

    meta = {
        "u_axis_m": u_axis,
        "r_axis_m": r_axis,
        "counts": {int(b): int(np.sum(contrib_b==b)) for b in range(1, max_bounce+1)},
    }
    return {"layers": layers, "meta": meta, "contrib": {"u": contrib_u, "r": contrib_r, "I": contrib_I, "bounce": contrib_b}}
