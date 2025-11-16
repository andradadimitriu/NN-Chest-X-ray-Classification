import pandas as pd


df = pd.read_csv("archive/indiana_reports.csv")
mesh = df.loc[:, 'MeSH']

codes = {}
for item in range(mesh.shape[0]):
    codes_together = mesh[item]
    list_codes = codes_together.split(';')
    for elem in list_codes:
        codes[elem] = None
codes


