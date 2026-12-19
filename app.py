"""app.py - our website for Topic 11: what makes people live longer?"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import streamlit as st
from scipy import stats
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from tools import load_data

st.set_page_config(page_title="What makes people live longer?", page_icon="🌍")


@st.cache_data                          # load the data once
def get_data():
    return load_data()


@st.cache_resource                      # train the models once
def train_models(data, features, target):
    X_train, X_test, y_train, y_test = train_test_split(data[features], data[target], test_size=0.25, random_state=0)
    baseline = DummyRegressor(strategy="mean").fit(X_train, y_train)        # always the mean
    linear = LinearRegression().fit(X_train, y_train)
    network = make_pipeline(StandardScaler(),                                # scaling + network
                            MLPRegressor(hidden_layer_sizes=(32, 16), max_iter=5000, random_state=0))
    network.fit(X_train, y_train)
    return baseline, linear, network, X_test, y_test


data = get_data()
FEATURES = ["log_gdp", "health_spending", "doctors", "education", "urban", "water"]
TARGET = "life_expectancy"

st.title("🌍 What makes people live longer?")
st.caption("Final project · Introduction to Python and ML · Team: Natalia, Darya")

# ---------------------------------------------------------------- 1. the question
st.header("1️⃣ Our question")
st.markdown("""
**Question:** Which factor is most strongly connected with life expectancy: GDP per capita, health expenditure,
number of doctors, education, access to clean water, or urban population?

**What we expected (our hypothesis, written in the README on 17 December 2026):** GDP per capita and access to clean water
have the strongest positive correlation with life expectancy.
""")

# ---------------------------------------------------------------- 2. the data
st.header("2️⃣ Our data")
st.markdown("""
**Source:** World Bank Open Data - 7 indicators, each in a separate CSV file, joined by the country code.
We use the year **2018** (the most complete data, before COVID). If a country has no number for 2018,
we take 2017, 2016 or 2015. Rows like "World" or "High income" are not countries: we found them because they have
no region in the World Bank file metadata_country.csv, so we removed them. We kept only the countries that have all
the numbers - 217 countries became 157 (we lost 60).
""")
st.write(f"{len(data)} countries, {data.shape[1]} columns")
st.dataframe(data.head(10))

# ---------------------------------------------------------------- 3. what the data shows
st.header("3️⃣ What the data shows")

# descriptive statistics (50% = median)
st.dataframe(data[[TARGET] + FEATURES].describe().round(2))

# chart 1: GDP, normal and log scale
st.subheader("Life expectancy vs GDP")
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
data.plot(kind="scatter", x="gdp", y=TARGET, ax=left, alpha=0.6)
left.set(xlabel="GDP per person (US$)", ylabel="Life expectancy (years)", title="Normal scale")
data.plot(kind="scatter", x="gdp", y=TARGET, ax=right, alpha=0.6, logx=True)
right.set(xlabel="GDP per person (US$), log scale", ylabel="Life expectancy (years)", title="Log scale")
st.pyplot(fig)
st.markdown("On the log scale the points make almost a straight line - that is why our model uses `log_gdp`.")

# chart 2: life expectancy by region
st.subheader("Life expectancy by region")
box = sns.catplot(data=data, x=TARGET, y="region", kind="box", height=4, aspect=2)
box.set(xlabel="Life expectancy (years)", ylabel="Region", title="Life expectancy by region")
st.pyplot(box.figure)
st.markdown("Sub-Saharan Africa has the lowest life expectancy. North America has only 2 countries.")

# chart 3: correlation heatmap
st.subheader("Which indicator is most connected with life expectancy?")
fig, ax = plt.subplots(figsize=(7, 5))
sns.heatmap(data[[TARGET] + FEATURES].corr().round(2), annot=True, cmap="Blues", ax=ax)   # annot: numbers in the squares
ax.set(xlabel="Indicator", ylabel="Indicator", title="Correlation heatmap")
st.pyplot(fig)
st.markdown("The strongest is `log_gdp`, then `water` and `education`. Correlation is not causation!")

# chart 4: changes with a widget
st.subheader("Explore it yourself")
column = st.selectbox("Choose an indicator", FEATURES)
fig, ax = plt.subplots()
ax.scatter(data[column], data[TARGET], alpha=0.6)
ax.set(xlabel=column, ylabel="Life expectancy (years)", title=f"Life expectancy vs {column}")
st.pyplot(fig)


st.subheader("Test 1: correlation")
for feature in FEATURES:
    result = stats.pearsonr(data[feature], data[TARGET])
    st.write(feature, "  r =", round(result.statistic, 2), "  p =", round(result.pvalue, 3))
st.markdown("""
**H₀:** There is no link between the indicator and life expectancy (r = 0).

**Result:** Every p-value is below 0.05, so we reject H₀ for all 6 indicators. A p-value of 0.0 means it is smaller than 0.001.

**In plain words:** GDP has the strongest link with life expectancy (r = 0.86), followed by clean water and education.
Health spending has the weakest. Still, correlation is not causation: richer countries also have more doctors and more schools.
""")

st.subheader("Test 2: ANOVA")
st.write(data.groupby("region")[TARGET].mean().round(1))
africa = data[data["region"] == "Sub-Saharan Africa"][TARGET]
europe = data[data["region"] == "Europe & Central Asia"][TARGET]
asia = data[data["region"] == "East Asia & Pacific"][TARGET]
south_asia = data[data["region"] == "South Asia"][TARGET]
latin = data[data["region"] == "Latin America & Caribbean"][TARGET]
middle_east = data[data["region"] == "Middle East & North Africa"][TARGET]
north_america = data[data["region"] == "North America"][TARGET]
result = stats.f_oneway(africa, europe, asia, south_asia, latin, middle_east, north_america)
st.markdown(f"""
**H₀:** The mean life expectancy is the same in all regions.

**Result:** p-value = {result.pvalue:.3f}, below 0.05, so we reject H₀.

**In plain words:** Where you live matters. In Sub-Saharan Africa people live about 16 years shorter than in Europe.
""")

# ---------------------------------------------------------------- 4. our model
st.header("4️⃣ Our model")
baseline, linear, network, X_test, y_test = train_models(data, FEATURES, TARGET)

col1, col2, col3 = st.columns(3)
col1.metric("Baseline: always the mean", f"{mean_absolute_error(y_test, baseline.predict(X_test)):.1f} years")
col2.metric("Linear regression", f"{mean_absolute_error(y_test, linear.predict(X_test)):.1f} years")
col3.metric("Neural network (MLP)", f"{mean_absolute_error(y_test, network.predict(X_test)):.1f} years")
st.markdown("""
The linear regression is the best: it is wrong by about **2 years** on average, the baseline by almost 7.
The neural network is worse - with only 117 countries to learn from, it does not have enough data.
""")

st.subheader("Our Keras network (part I)")
results_file = Path("results/keras_results.json")                # made by keras_part.ipynb
if results_file.exists():
    keras_results = json.loads(results_file.read_text())
    metric = keras_results["metric"]
    col1, col2 = st.columns(2)
    col1.metric(f"Keras network: {metric}", f"{keras_results['keras_score']:.2f}")
    col2.metric(f"{keras_results['sklearn_model']}: {metric}", f"{keras_results['sklearn_score']:.2f}")
    st.caption(f"Network: {keras_results['network']} · {keras_results['epochs']} epochs · trained in keras_part.ipynb")
    st.image("results/keras_learning_curve.png")
    st.markdown("""
**Did the network beat the linear regression?** No. The network is off by 2.6 years on average, the linear regression by 2.1 years. We have only 117 countries to train on, and that is too little for a network. A simple straight line works better here.

**Is it overfitting?** No. The validation loss goes down and then stays flat, it does not go up again. The training loss is higher than the validation loss because Dropout switches off 20% of the neurons only while training.
""")
else:
    st.warning("No Keras results yet: run keras_part.ipynb - it saves results/keras_results.json and the learning curve.")

# ---------------------------------------------------------------- 5. try it yourself
st.header("5️⃣ Try it yourself")
st.markdown("Describe a country - our linear regression predicts its life expectancy.")

gdp = st.slider("GDP per person (US$)", 300, 100000, 6000)
values = {"log_gdp": np.log10(gdp)}                              # the model uses log GDP
for feature in FEATURES[1:]:                                     # a slider for each other column
    values[feature] = st.slider(feature, float(data[feature].min()), float(data[feature].max()),
                                float(data[feature].median()))

new_row = data[FEATURES].head(1).copy()                          # a table with one row
for feature in FEATURES:
    new_row[feature] = values[feature]                           # the visitor's values
st.metric("The model predicts", f"{linear.predict(new_row)[0]:.1f} years")

st.subheader("Countries that live longer or shorter than the model expects")
data["predicted"] = linear.predict(data[FEATURES]).round(1)
data["difference"] = (data[TARGET] - data["predicted"]).round(1)   # + = longer than expected
columns = ["country", "region", TARGET, "predicted", "difference"]

st.markdown("**5 countries living LONGER than expected**")
st.dataframe(data.sort_values("difference", ascending=False)[columns].head(5).round(1))
st.markdown("**5 countries living SHORTER than expected**")
st.dataframe(data.sort_values("difference")[columns].head(5).round(1))

st.header("6️⃣ Is our result real?")
st.markdown("""
- **Limitations of our data:** We lost 60 of 217 countries because some numbers were missing - many small islands,
  but also China, Ukraine and countries at war (Syria, Yemen, Somalia), where data is hard to collect.
  Some numbers are from 2015-2017, not 2018. North America has only 2 countries.
- **Limitations of our model:** We trained on only 117 countries and tested on 40, so the error can change a lot
  with a different split. The model shows connections, not causes.
- **What surprised us:** Our hypothesis was right - GDP and clean water are the two strongest. But health spending
  is the weakest, even though we expected it to matter a lot.
- **What the AI got wrong (and how we noticed):** The first version of tools.py (written with AI help) used only the
  year 2022, but many countries had no data for doctors and education in that year - we were left with only 86 countries,
  and the project needs at least 150. We noticed it when we counted the rows. It took us several tries to fix tools.py:
  now we use 2018 and fill the gaps with 2017, 2016 or 2015, so we keep 157 countries.
- **With more time we would:** Use data from many years, not only 2018, and add more indicators (e.g. vaccination).
""")
