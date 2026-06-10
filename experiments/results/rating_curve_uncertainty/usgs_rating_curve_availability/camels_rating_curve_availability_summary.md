# CAMELS-US / USGS rating-curve availability audit

- Generated UTC: 2026-06-10T23:51:38.133041+00:00
- Basin list: `examples\06-Finetuning\531_basin_list.txt`
- CAMELS attributes: `data\camels_attributes_v2.0`
- Output directory: `experiments\results\rating_curve_uncertainty\usgs_rating_curve_availability`
- Cache directory: `data\external\usgs_rating_curve_availability`
- Mode: full
- Download rating files: false
- Retry failed only: true
- Force field measurements: false
- Max retries per endpoint request: 5
- Field-measurement batch size: 10
- API key env var: `USGS_API_KEY`
- API key present: true

## Counts

- Sites audited: 531
- Any public rating table: 512
- Base rating table: 0
- Exsa rating table: 512
- Corr rating table: 512
- Discharge 00060 metadata: 531
- Stage/gage-height 00065 metadata: 523
- Field measurements available: 531
- Current-rating diagnostic candidates: 512
- Field-measurement uncertainty candidates: 531
- High-flow follow-up candidates: 531
- Historical reconstruction candidates: 523
- Failed query count: 8
- Failed endpoint count: 8

Rating availability counts are computed from rating endpoint fields and are not suppressed by field-measurement failures.

## Query health

- Rating API queries succeeded: true
- Field measurement queries succeeded: true
- Stage/discharge metadata queries succeeded: false

## Endpoint statuses

- rating: OK: 531
- timeseries_metadata: OK: 523, PARTIAL_query_failed: 8
- field_measurement: OK: 531

## Feasibility classes

- A_current_rating_available: 512
- B_field_measurement_fit_possible: 19

## Scope notes

- USGS rating tables are rating information, not uncertainty distributions.
- A current/public rating table may not represent the historical rating used for each CAMELS daily discharge value.
- True historical target uncertainty would require stage records, rating versions, shifts, direct measurements, and station-specific metadata.
- Field measurements can support uncertainty fitting for selected basins, but a full CAMELS-wide reconstruction is a separate hydrometric data project.
- This audit only determines feasibility and public-data availability.
- High-flow candidates are screening flags based on measurement counts plus discharge metadata; they still require a later local-flow-percentile check.

## Full-run command

```powershell
R:\Code\Envs\nh_quantum\python.exe experiments\rating_curve_uncertainty\audit_usgs_rating_curve_availability.py --full --resume --retry-failed-only --sleep-seconds 1 --timeout-seconds 120 --max-retries 5
```
