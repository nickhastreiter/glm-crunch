# glm-crunch

Packs every lightning flash seen by NOAA's GOES Geostationary Lightning Mapper (GLM) over the contiguous US and nearby
waters into one small binary file per UTC day, for replaying past lightning in a browser.

Input is NOAA's public GLM Level 2 LCFA files on AWS Open Data (`noaa-goes16`, `noaa-goes17`, `noaa-goes18`,
`noaa-goes19`). The file format is described at the top of `crunch.py`.

```
pip install numpy h5py brotli
python crunch.py --side east --from 2020-07-01 --to 2020-07-01 --out out
```

Or run the **Crunch** workflow by hand with a date range.

GLM data: NOAA, public domain. Code: MIT.
