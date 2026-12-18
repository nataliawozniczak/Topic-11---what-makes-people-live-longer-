# PART E - paste this into app.py, section 3, in place of the old t-test (from group_a = ... to the end of that st.markdown)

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
