# Human data (not included)

The analysis uses the public replication files of:

Porter, E., Velez, Y., and Wood, T. J. (2023). Correcting COVID-19 vaccine misinformation in 10 countries. *Royal Society Open Science*, 10: 221097. https://doi.org/10.1098/rsos.221097

Get them from either source:
- GitHub: https://github.com/thomasjwood/kz_multicountry (Code → Download ZIP gives `kz_multicountry-main.zip`)
- Harvard Dataverse: https://doi.org/10.7910/DVN/OFPUAD

Unpack the zip here, so that the files are at `data/kz_multicountry-main/t1.rds`, `t2.rds`, `t3.rds`, `t3_2.rds`, `t4.rds`. The analysis script finds `t2.rds` anywhere under `data/`.

Files used: `t2.rds` (accuracy ratings per respondent and claim; wave 1 only) and `t3_2.rds` (respondent covariates: birth year, gender, ideology, party, education, income). The key is `caseid` + `geo_country_code`; claims are labelled `global 1` (Gates Foundation profits), `global 2` (mRNA alters DNA) and `country specific`.

For the notebooks, add `kz_multicountry-main.zip` as a Kaggle dataset (Add Input) or upload it to Colab; the first cell of each notebook finds and unpacks it.
