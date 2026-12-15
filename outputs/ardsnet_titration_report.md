# ARDSNet Lower-PEEP / FiO2 Titration Protocol Summary

- **Plateau Pressure Limit**: <= 30.0 cmH2O
- **Driving Pressure Limit**: <= 14.0 cmH2O
- **Tidal Volume Target**: 6.0 mL/kg PBW (bounds 4.0-8.0 mL/kg)
- **Controller PEEP Bounds**: 5.0-20.0 cmH2O

## Titration Step Matrix

| Step | FiO2 | PEEP (cmH2O) | Effective DeltaP Limit (cmH2O) | Risk Zone | Controller Cap |
| ---: | :---: | :---: | :---: | --- | :---: |
| 1 | 0.30 | 5.0 | <= 14.0 | Standard (PEEP 5-8) | Yes |
| 2 | 0.40 | 5.0 | <= 14.0 | Standard (PEEP 5-8) | Yes |
| 3 | 0.40 | 8.0 | <= 14.0 | Standard (PEEP 5-8) | Yes |
| 4 | 0.50 | 8.0 | <= 14.0 | Standard (PEEP 5-8) | Yes |
| 5 | 0.50 | 10.0 | <= 14.0 | Moderate (PEEP 10-14) | Yes |
| 6 | 0.60 | 10.0 | <= 14.0 | Moderate (PEEP 10-14) | Yes |
| 7 | 0.70 | 10.0 | <= 14.0 | Moderate (PEEP 10-14) | Yes |
| 8 | 0.70 | 12.0 | <= 14.0 | Moderate (PEEP 10-14) | Yes |
| 9 | 0.70 | 14.0 | <= 14.0 | Moderate (PEEP 10-14) | Yes |
| 10 | 0.80 | 14.0 | <= 14.0 | Moderate (PEEP 10-14) | Yes |
| 11 | 0.90 | 14.0 | <= 14.0 | Moderate (PEEP 10-14) | Yes |
| 12 | 0.90 | 16.0 | <= 14.0 | High Rescue (PEEP 16-24) | Yes |
| 13 | 0.90 | 18.0 | <= 12.0 | High Rescue (PEEP 16-24) | Yes |
| 14 | 1.00 | 18.0 | <= 12.0 | High Rescue (PEEP 16-24) | Yes |
| 15 | 1.00 | 20.0 | <= 10.0 | High Rescue (PEEP 16-24) | Yes |
| 16 | 1.00 | 22.0 | <= 8.0 | High Rescue (PEEP 16-24) | Rescue (>20) |
| 17 | 1.00 | 24.0 | <= 6.0 | High Rescue (PEEP 16-24) | Rescue (>20) |
