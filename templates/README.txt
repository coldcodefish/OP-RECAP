Fill these templates with your own data. Empty cells are not zeros.
Concentrations refer to analyte mass unless unit explicitly states analyte molarity.
Use one row per sample and compound. Same-sample biological measurements belong in samples.csv.
response is oriented so larger values mean the chosen response of interest.
region identifies a geographical/campaign grouping. Do not treat repeated samples as independent.
toc and other_pollutant_sum are optional background covariates.
If retaining the detected column, enter true for every quantified row and false for nondetects.
Delete the detected column only when all rows are quantified.
A future_samples.csv table should contain sample_id and any fitted background columns, but no response is required.
For pairs, both endpoint IDs must occur in chemistry.csv.
