# Land-Cover Reclassification Scheme

## Source dataset
GLC-FCS30D Global 30 m Land-Cover Dynamics Dataset.

## Reclassification

| New code | Class | Original GLC-FCS30D codes |
|---|---|---|
| 1 | Cropland | 10, 11, 12, 20 |
| 2 | Vegetation and other natural cover | 51, 52, 61, 62, 71, 72, 81, 82, 91, 92, 120, 121, 122, 130, 140, 150, 152, 153 |
| 3 | Wetland | 181, 182, 183, 184, 185, 186, 187 |
| 4 | Built-up | 190 |
| 5 | Bare land | 200, 201, 202 |
| 6 | Water | 210 |
| 0 | NoData / unclassified | Other values |

## Methodological note
The original fine classification system was aggregated into six
classes to simplify temporal land-cover comparison, transition
analysis and Markov modelling.

The vegetation and other natural cover category combines forest,
shrubland, grassland, lichens and mosses, and sparse vegetation.
This aggregation reduces thematic detail and should be considered
when interpreting land-cover transitions.

The classification represents a thematic grouping of the
GLC-FCS30D product and is not an independent ground-truth survey.
