"""Extend the motion fields just beyond the silhouette and store at 1/16-pixel precision."""
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter

folder = Path(__file__).resolve().parent
fields = np.load(folder.parents[1]/'tmp/gaze/motion.npy')
for view in fields:
    indices = distance_transform_edt(np.isnan(view[:,:,0]),return_distances=False,return_indices=True)
    view[:] = gaussian_filter(view[tuple(indices)],(.85,.85,0))
assert abs(fields).max()<31
np.savez_compressed(folder/'motion.npz',flow=np.rint(fields*16).astype('int16'))
