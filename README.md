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

## Look files

`looks.py` builds smaller files for replays from the day files (monthly density packs, flashes by 0.25-degree place
block per year, long-exposure grids and images). Formats are at the top of `looks.py`. Run the **Looks** workflow by
hand after the day files are in place.

## Daily

The **Daily** workflow runs every night: it writes yesterday's day files for both satellites (and any recent day
missing from R2), then rebuilds that year's look files (A's month packs for the months written, C's place tiles, D's
year grid) and `looks/v1/index.json`. D's images are repainted only by **Looks**.
