# Custom geometry source

Place `CUSTOM.gpkg` in this folder, with a single polygon layer and a declared CRS.
Select `geometry_source: custom` under the region settings.

Required columns: `NUTS_ID` (unique string node ID), `CNTR_CODE` (country string),
`LEVL_CODE` (hierarchy level), and `geometry` (Polygon/MultiPolygon).
The column names follow GISCO for convenience; the regions need not be NUTS.
One country is required per node. Existing parameter data cover ZEN countries;
adding geometry does not supply parameter data for additional countries.

Edit the citation in `CustomGeometry._set_metadata` to cite the actual sources.
Change `_set_path` or `_set_data` if using a different file name, layer or format.
The shared resolver performs node selection, exclusions and polygon repairs.

Hierarchy overlap/gap checks are enabled by default. Keep them enabled only if
IDs and reference coverage follow the documented complete NUTS-style hierarchy.
Otherwise set `resolve_nuts_overlaps: false` and `check_nuts_gaps: false` and
provide the intended non-overlapping regions. Country coverage is then unknown,
and population retention uses polygon overlap rather than a completeness shortcut.
