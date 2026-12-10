# kawnna-weather

Hourly real cloud images for [Kawnna.com](https://kawnna.com)'s Earth page.

Every hour a GitHub Actions job (`.github/workflows/clouds.yml`, script `make_clouds.py`) builds the newest global cloud
cover images and publishes them on GitHub Pages (branch `gh-pages`, replaced each time, no history):

- `manifest.json` – the last 24 hourly frames (UTC times) and the newest one
- `frames/YYYYMMDDHH.webp` – 1024×512 cloud cover per hour (grey = cloud amount, alpha = real data available)
- `latest.webp` – 2048×1024 cloud cover of the newest hour
- `meta.json` – diagnostics

## Data sources (free and open)

- **NOAA/NESDIS Global Mosaic of Geostationary Satellite Imagery (GMGSI)**, longwave infrared, hourly
  (GOES-18, GOES-19, Himawari-9, Meteosat-9, Meteosat-10), from the NOAA Open Data Dissemination program on AWS
  (`s3://noaa-gmgsi-pds`).
- **NASA GIBS** (Global Imagery Browse Services, part of NASA's EOSDIS): polar-orbiter infrared brightness
  temperature for the polar caps. *We acknowledge the use of imagery provided by services from NASA's Global Imagery
  Browse Services (GIBS), part of NASA's Earth Science Data and Information System (ESDIS).*
