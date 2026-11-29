import pandas as pd, t71
from multivariate_probit import __version__
t71.run(ds=(32, 48))
df = pd.concat([pd.read_csv(t71.OUT / "results_d16.csv"), pd.read_csv(t71.OUT / "results.csv")])
df.to_csv(t71.OUT / "results.csv", index=False)
t71.summary(df, __version__)
