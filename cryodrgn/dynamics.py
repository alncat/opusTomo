'''
Rigid-body motion analysis for a series of volumes (e.g. a PC traversal).

Shared by two callers so that the geometry is defined in exactly one place:
  * parse_multi_pose_star --volumes, which turns a series into multi-body
    rotation axes for mask_params.pkl
  * the analyze_dynamics command, which reports whether a series contains
    motion that defines an axis at all

Frame-pair lever crosses give a pivot-dependent axis. When the trajectory
resolves a plane independently, its normal removes bias from an axially
offset pivot. A nearly straight or noisy trajectory only supports a
conditional estimate.
'''

import numpy as np
import torch
import torch.nn.functional as F

from cryodrgn import utils

log = utils.log


def center_of_mass(volume):
    '''Centre of mass, principal radii and principal axes of a volume.

    Returns (center, radii, axes) with radii ascending and axes[k] the axis
    matching radii[k] -- models.py pairs them by index in its body mask, so
    they must come from the same call.
    '''
    N = volume.shape[-1]
    x_idx = torch.linspace(0, N-1, N) - (N-1)/2  # geometric centre of the sampling grid
    grid = torch.meshgrid(x_idx, x_idx, x_idx, indexing='ij')
    grid = torch.stack([grid[2], grid[1], grid[0]], dim=-1)  # (x, y, z)
    vol = ((volume > 0).float()*volume).unsqueeze(-1)
    mass = vol.sum()
    assert mass.item() > 0, "volume has no positive density"
    center = (vol*grid).sum(dim=(0, 1, 2))/mass
    centered = grid - center
    # Density-weighted spatial second moments about the centre.
    matrix = (centered.unsqueeze(-1)*centered.unsqueeze(-2)*vol.unsqueeze(-1)).sum(dim=(0, 1, 2))
    eigvals, eigvecs = np.linalg.eigh(matrix.numpy())
    order = np.argsort(eigvals)  # ascending; eigh already sorts, kept for safety
    radii = torch.as_tensor(np.sqrt(np.clip(eigvals[order], 0, None)/float(mass))).float()
    axes = torch.from_numpy(eigvecs[:, order].T).float()  # axes[k] <-> radii[k]
    return center, radii, axes


def load_volume_series(directory, count):
    """Read reference maps on a common cubic voxel grid."""
    from pathlib import Path
    from cryodrgn import dataset, mrc

    if count < 2:
        raise ValueError("motion analysis requires at least two reference maps")
    vols = []
    for i in range(count):
        path = str(Path(directory) / f'reference{i}.mrc')
        apix = float(mrc.MRCHeader.parse(path).get_apix())
        volume = dataset.VolData(path).get()
        if not np.isfinite(apix) or apix <= 0:
            raise ValueError(f"{path}: invalid map pixel size {apix}")
        if i == 0:
            first_apix = apix
        elif volume.shape != vols[0].shape or not np.isclose(apix, first_apix):
            raise ValueError(f"{path}: inconsistent volume grid in series")
        vols.append(volume)
    return vols, first_apix


def register_masks(masks, volume_box, mask_to_volume):
    """Sample co-centred masks at volume voxel centres, with zero outside the mask box."""
    if not np.isfinite(mask_to_volume) or mask_to_volume <= 0:
        raise ValueError("mask and volume pixel sizes must be positive")
    masks = masks.float()
    n = masks.shape[-1]
    coord = torch.arange(volume_box, device=masks.device, dtype=masks.dtype) - (volume_box-1)/2
    coord = coord * (2 / ((n-1) * mask_to_volume))
    z, y, x = torch.meshgrid(coord, coord, coord, indexing='ij')
    grid = torch.stack((x, y, z), dim=-1)[None]
    return F.grid_sample(masks.clamp_min(0)[None], grid, align_corners=True)[0]


def com_trajectory(vols, mask, scale=1.0):
    '''(T, 3) centres of mass of one body across a volume series.'''
    return torch.stack([center_of_mass(v*mask)[0]*scale for v in vols], dim=0)


def trajectory_stats(traj):
    '''Net displacement vs path length.

    coherence = path/displacement is ~1 for a body moving steadily along an arc
    and grows without bound as the centre of mass merely jitters, which is the
    signature of a series with no real motion in it.
    '''
    steps = (traj[1:] - traj[:-1]).norm(dim=-1)
    displacement = float((traj[-1] - traj[0]).norm())
    path_length = float(steps.sum())
    return dict(displacement=displacement,
                path_length=path_length,
                coherence=path_length/max(displacement, 1e-12))


def fit_rotation_axis(traj, pivot):
    '''Fit a rotation axis to a centre-of-mass trajectory, using every frame pair.

    traj  : (T, 3) centres of mass, T >= 2
    pivot : (3,) point the body rotates about

    The initial axis is the normalised sum of r_i x r_j over all frame pairs, where
    r_t = pivot - c_t. Each term equals r_i x (c_i - c_j), so the long lever arm
    is what sets the scale, and pairs of well-separated frames -- which sweep the
    largest angle -- dominate the sum while noise averages down. This reduces to
    the classic first-vs-last cross product when T = 2.

    Dispersion measures agreement of pairwise lever crosses. An axial pivot
    offset can bias them all. Use the trajectory plane when its second
    spatial dimension exceeds both the perpendicular scatter and the estimated
    frame noise. Otherwise retain the pivot estimate and flag its uncertainty.
    A COM trajectory alone cannot detect spin in place or exclude screw motion.
    '''
    traj = torch.as_tensor(traj).float()
    pivot = torch.as_tensor(pivot).float()
    assert traj.ndim == 2 and traj.shape[-1] == 3, f"expected (T,3), got {tuple(traj.shape)}"
    assert traj.shape[0] >= 2, "need at least 2 frames"

    lever = pivot - traj                                  # (T,3) lever arms
    T = traj.shape[0]
    i, j = torch.triu_indices(T, T, offset=1)
    crosses = torch.cross(lever[i], lever[j], dim=-1)      # (P,3), |.| ~ sin of swept angle
    total = crosses.sum(dim=0)
    if float(total.norm()) < 1e-12:                        # no resolvable rotation at all
        axis = _any_perpendicular(lever[0])
        return dict(axis=axis, dispersion=90.0, swept_angle=0.0, out_of_plane=0.0,
                    lever=float(lever[0].norm()), well_defined=False, plane_resolved=False)
    axis = total/total.norm()

    # how consistent are the individual pair estimates? weight out the near-degenerate
    # pairs (adjacent frames) by keeping only those with a usable cross-product norm
    norms = crosses.norm(dim=-1)
    keep = norms > 0.25*float(norms.max())
    if int(keep.sum()) >= 2:
        unit = crosses[keep]/norms[keep].unsqueeze(-1)
        cos = (unit @ axis).clamp(-1.0, 1.0)
        dispersion = float(np.degrees(np.median(np.arccos(cos.numpy()))))
    else:
        dispersion = 90.0

    centred = traj - traj.mean(dim=0)
    plane_resolved = False
    if T >= 4:
        _, singular, vt = torch.linalg.svd(centred, full_matrices=False)
        # Third differences suppress smooth arcs. Independent frame noise has
        # 20 times the per-coordinate variance after this difference.
        noise = traj.diff(n=3, dim=0).square().mean().sqrt() / np.sqrt(20.)
        widths = singular / np.sqrt(T)
        floor = 1e-5 * max(float(widths[0]), 1.)
        plane_resolved = float(widths[1]) > max(3*float(widths[2]), 3*float(noise), floor)
        if plane_resolved:
            normal = vt[-1]
            axis = -normal if torch.dot(normal, axis) < 0 else normal

    out_of_plane = float((centred @ axis).pow(2).mean().sqrt())


    # swept angle: accumulate frame to frame in the plane, so a >180 deg sweep adds up
    planar = lever - torch.outer(lever @ axis, axis)
    swept = 0.0
    for a, b in zip(planar[:-1], planar[1:]):
        na, nb = float(a.norm()), float(b.norm())
        if na < 1e-9 or nb < 1e-9:
            continue
        cos = float(torch.dot(a, b))/(na*nb)
        step = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
        if float(torch.dot(torch.cross(a, b, dim=-1), axis)) < 0:
            step = -step
        swept += step

    well_defined = plane_resolved and dispersion < 15.0 and abs(swept) > 0.5
    return dict(axis=axis, dispersion=dispersion, swept_angle=swept,
                out_of_plane=out_of_plane, lever=float(lever[0].norm()),
                well_defined=well_defined, plane_resolved=plane_resolved)


def _any_perpendicular(v):
    '''Some unit vector perpendicular to v, for the no-motion fallback.'''
    v = torch.as_tensor(v).float()
    if float(v.norm()) < 1e-12:
        return v.new_tensor([0., 0., 1.])
    probe = torch.tensor([1., 0., 0.]) if abs(float(v[0])) < 0.9*float(v.norm().clamp(min=1e-12)) \
        else torch.tensor([0., 1., 0.])
    out = torch.cross(v, probe, dim=-1)
    return out/out.norm().clamp(min=1e-12)


def axis_from_endpoints(traj, pivot):
    '''The legacy first-vs-last lever-arm cross product, for comparison only.'''
    pivot = torch.as_tensor(pivot).float()
    r0 = pivot - traj[0]
    r1 = pivot - traj[-1]
    cr = torch.cross(r0, r1, dim=-1)
    n = float(cr.norm())
    if n < 1e-12:
        return None
    return cr/n


def angle_between(a, b):
    '''Angle between two axes, in degrees.'''
    a = torch.as_tensor(a).float()
    b = torch.as_tensor(b).float()
    cos = float(torch.dot(a, b)/(a.norm()*b.norm()).clamp(min=1e-12))
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def orientation_from_axis(lever_dir, axis):
    '''Right-handed frame mapping the lever arm to x and the rotation axis to z.

    models.py conjugates the predicted body rotation with this matrix, so it must
    be a proper rotation (det = +1); a reflection would silently flip the
    chirality of every learned body rotation.
    '''
    lever_dir = torch.as_tensor(lever_dir).float()
    axis = torch.as_tensor(axis).float()
    if not torch.isfinite(axis).all() or float(axis.norm()) < 1e-12:
        raise ValueError("Cannot build a body frame from a zero or nonfinite axis")
    axis = F.normalize(axis, dim=0)
    y = torch.cross(axis, lever_dir, dim=-1)
    if float(y.norm()) < 1e-6:
        y = _any_perpendicular(axis)
    y = F.normalize(y, dim=0)
    x = F.normalize(torch.cross(y, axis, dim=-1), dim=0)
    y = torch.cross(axis, x, dim=-1)
    return torch.stack([x, y, axis], dim=0)


def common_translation(a, b):
    """Does the relative COM vector stay constant to 1% of the shared motion?"""
    da, db = a - a[0], b - b[0]
    relative = float((da - db).norm(dim=-1).max())
    common = float(((da + db)/2).norm(dim=-1).max())
    return common > 1e-5 and relative <= max(1e-5, 0.01*common)


def interpret_pair(axis_a, axis_b):
    '''Classify the relative sense of two bodies' axes in a two-body system.

    ~180 deg (antiparallel) is the signature of an internal hinge: the bodies
    swing against each other. ~0 deg means both centres of mass move the same
    way, i.e. the whole complex is drifting rather than flexing -- useless for
    multi-body refinement even though the trajectories look perfectly clean.
    '''
    ang = angle_between(axis_a, axis_b)
    if ang > 140:
        kind = 'hinge (antiparallel)'
    elif ang < 40:
        kind = 'global drift (parallel)'
    else:
        kind = 'uncorrelated'
    return ang, kind
