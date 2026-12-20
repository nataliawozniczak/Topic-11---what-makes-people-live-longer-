# Topic 11: What makes people live longer?

## Question
Which factor is most strongly connected with life expectancy: GDP per capita, health expenditure, number of doctors, access to clean water, or urban population?

## Hypothesis
We expect GDP per capita and access to clean water to have the strongest positive correlation with life expectancy.

## Who did what

**Natalia**
- tools.py: joining the files, removing rows that are not countries, missing values, log GDP (part C)
- Statistical tests: correlation and ANOVA (part E)
- Keras network in keras_part.ipynb and the files in results/ (part I)
- Putting the website online on Streamlit Community Cloud

**Darya**
- Downloading the data from the World Bank (part B)
- Charts (part D)
- scikit-learn models: baseline, linear regression, MLP (part F)
- The website app.py and Try it yourself (part G)
  
**Together:** the question, the hypothesis and Is our result real?
  
## Data
World Bank Open Data, downloaded as CSV files from data.worldbank.org. 7 indicators: life expectancy, GDP per capita, health expenditure per capita, physicians per 1,000 people, secondary school enrollment, urban population, access to basic drinking water.
Year 2018 (if missing: 2017, 2016 or 2015). 157 countries after cleaning.
We added secondary school enrollment (education) as a sixth indicator.
