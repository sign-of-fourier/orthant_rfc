import pandas as pd, t71
from multivariate_probit import __version__
prev = pd.read_csv(t71.OUT / "results_d16_32_48loose.csv")
t71.run(ds=(48,))
new = pd.read_csv(t71.OUT / "results.csv")
df = pd.concat([prev[prev.d < 48], new])
df.to_csv(t71.OUT / "results.csv", index=False)
t71.summary(df, __version__)
