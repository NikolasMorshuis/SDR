---
license: other
license_name: fastmri-data-sharing-agreement
license_link: https://fastmri.med.nyu.edu/
tags: [mri, medical-imaging, fastmri]
---

# Example slice for SDR

One preprocessed knee slice (`file1000277`, slice 18, 12x acceleration) for the demos of [SDR](https://github.com/NikolasMorshuis/SDR).

The data comes from the NYU fastMRI Initiative database (fastmri.med.nyu.edu) and is shared with permission from NYU. The fastMRI terms of use apply. The box annotation comes from [fastMRI+](https://github.com/microsoft/fastmri-plus).

Load it with `sdr.data.Sample.load(path)`. The file contains `image`, `kspace`, `maps`, `mask`, `init_recon` (from DDIP), `boxes` and `labels`.
