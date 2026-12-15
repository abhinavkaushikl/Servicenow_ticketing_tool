# Banner source

Regenerates `../banner-dark.svg`, `../banner-light.svg`, `../footer-dark.svg`
and `../footer-light.svg` from scratch. Text is rendered to real glyph
outlines (HarfBuzz + fontTools), so the SVGs need no installed fonts to
display correctly anywhere.

```bash
npm install
python3 make_banner.py ..
python3 make_footer.py ..
```

`FONTSOURCE_DIR` defaults to `./node_modules/@fontsource`.

The SMOTE bar and gauge needle use the dataset's real class split (40,000
met / 10,000 breached, 80/20) computed from
`data/raw/itsm_sla_tickets_dataset_extended.csv` — edit `SMOTE_BEFORE` /
`BREACH_RATE` at the top of `make_banner.py` if the dataset changes.
