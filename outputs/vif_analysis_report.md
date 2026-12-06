# Temporal Feature Collinearity & Variance Inflation Factor (VIF) Audit

## Summary

- **Total Audited Features**: `47`
- **High Collinearity (`VIF > 10`)**: `24`
- **Moderate Collinearity (`5 <= VIF <= 10`)**: `7`
- **Low Collinearity (`VIF < 5`)**: `16`

## Feature VIF Rankings

| Feature | VIF | R-Squared | Collinearity Tier |
| :--- | :--- | :--- | :--- |
| `peep` | 9999.990 | 0.9999 | High (> 10) |
| `tidal_volume` | 9999.990 | 1.0000 | High (> 10) |
| `rox_index_delta_3h` | 9999.990 | 1.0000 | High (> 10) |
| `fio2_slope_3h` | 9999.990 | 1.0000 | High (> 10) |
| `fio2_delta_3h` | 9999.990 | 1.0000 | High (> 10) |
| `spo2_slope_3h` | 9999.990 | 1.0000 | High (> 10) |
| `spo2_delta_3h` | 9999.990 | 1.0000 | High (> 10) |
| `driving_pressure_slope_3h` | 9999.990 | 1.0000 | High (> 10) |
| `driving_pressure_delta_3h` | 9999.990 | 1.0000 | High (> 10) |
| `rox_index_slope_3h` | 9999.990 | 1.0000 | High (> 10) |
| `peep_set` | 9999.990 | 0.9999 | High (> 10) |
| `tidal_volume_obs` | 9999.990 | 1.0000 | High (> 10) |
| `sf_ratio` | 27.180 | 0.9632 | High (> 10) |
| `sf_ratio_roll3h_mean` | 20.901 | 0.9522 | High (> 10) |
| `mean_arterial_pressure` | 19.884 | 0.9497 | High (> 10) |
| `driving_pressure` | 19.828 | 0.9496 | High (> 10) |
| `spo2` | 19.769 | 0.9494 | High (> 10) |
| `vt_per_kg_pbw` | 15.315 | 0.9347 | High (> 10) |
| `spo2_roll3h_mean` | 15.114 | 0.9338 | High (> 10) |
| `driving_pressure_roll3h_mean` | 12.966 | 0.9229 | High (> 10) |
| `map_art` | 11.911 | 0.9160 | High (> 10) |
| `plateau_pressure` | 11.865 | 0.9157 | High (> 10) |
| `heart_rate_roll3h_mean` | 11.265 | 0.9112 | High (> 10) |
| `heart_rate` | 11.148 | 0.9103 | High (> 10) |
| `map_nbp` | 8.773 | 0.8860 | Moderate (5 - 10) |
| `pf_ratio` | 7.421 | 0.8653 | Moderate (5 - 10) |
| `fio2` | 7.367 | 0.8643 | Moderate (5 - 10) |
| `pf_ratio_roll3h_mean` | 5.660 | 0.8233 | Moderate (5 - 10) |
| `respiratory_rate` | 5.393 | 0.8146 | Moderate (5 - 10) |
| `peep_total` | 5.378 | 0.8141 | Moderate (5 - 10) |
| `respiratory_rate_roll3h_mean` | 5.288 | 0.8109 | Moderate (5 - 10) |
| `rox_index` | 4.509 | 0.7782 | Low (< 5) |
| `pao2` | 2.994 | 0.6660 | Low (< 5) |
| `pbw_kg` | 1.906 | 0.4753 | Low (< 5) |
| `minute_volume` | 1.733 | 0.4231 | Low (< 5) |
| `ph` | 1.552 | 0.3555 | Low (< 5) |
| `lactate` | 1.505 | 0.3355 | Low (< 5) |
| `pf_ratio_roll3h_std` | 1.485 | 0.3267 | Low (< 5) |
| `paco2` | 1.415 | 0.2934 | Low (< 5) |
| `tidal_volume_set` | 1.370 | 0.2699 | Low (< 5) |
| `sf_ratio_roll3h_std` | 1.340 | 0.2535 | Low (< 5) |
| `spo2_roll3h_std` | 1.329 | 0.2473 | Low (< 5) |
| `peak_insp_pressure` | 1.297 | 0.2293 | Low (< 5) |
| `age` | 1.210 | 0.1739 | Low (< 5) |
| `driving_pressure_roll3h_std` | 1.193 | 0.1617 | Low (< 5) |
| `respiratory_rate_roll3h_std` | 1.111 | 0.0997 | Low (< 5) |
| `heart_rate_roll3h_std` | 1.058 | 0.0544 | Low (< 5) |
