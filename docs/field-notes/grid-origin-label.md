# Same spacing, different origin: where did label 7 go?

A check of the output shape and voxel spacing would pass for both masks in this example. Yet one mask loses the only foreground voxel. The difference is the origin of the sampling grid.

## Run the comparison

The input is an 8 × 8 × 8 synthetic mask with 1 mm spacing. Its only foreground voxel is at index (3, 3, 3). Both output grids have shape (4, 4, 4) and spacing (2, 2, 2) mm. The second grid starts 1 mm farther along each axis.

```python
import numpy as np
from medaugmentx import MedVolume
from medaugmentx.transforms import ResampleToGrid

mask = np.zeros((8, 8, 8), dtype=np.uint8)
mask[3, 3, 3] = 7
source = MedVolume(mask.astype(np.float32), mask=mask, affine=np.eye(4))

for offset in (0, 1):
    target = np.diag([2.0, 2.0, 2.0, 1.0])
    target[:3, 3] = offset
    result = ResampleToGrid((4, 4, 4), target)(source)
    print(f"offset={offset} mm | label 7 voxels={np.count_nonzero(result.mask == 7)}")
```

Expected output:

```text
offset=0 mm | label 7 voxels=0
offset=1 mm | label 7 voxels=1
```

The first grid samples source indices 0, 2, 4 and 6 on each axis. None is 3. The second samples 1, 3, 5 and 7, so its output voxel (1, 1, 1) lands on the labeled source voxel. Both grids sample entirely within the source. Nearest-neighbor interpolation preserves the integer value at each sampled location, but a small structure can fall between all sampling points.

When checking a segmentation preprocessing step, record the source and target affines alongside per-class voxel counts. If a small class disappears, inspect where the target voxel centers fall before changing the interpolation order. In MedAugmentX, the `order` argument of `ResampleToGrid` controls the image interpolation. The mask always uses nearest neighbor.

This experiment isolates grid placement for one synthetic voxel. It does not estimate how often a structure disappears in a dataset or measure segmentation accuracy.
