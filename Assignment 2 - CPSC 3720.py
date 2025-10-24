import matplotlib.pyplot as matplot
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

# Loading data file
filePath = 'data_class.csv'
dataFile = pd.read_csv(filePath)

# Assigning the corresponding row values into numbers 1 or 0
dataFile['Death'] = dataFile['Death'].map({'Yes': 1, 'No': 0})
dataFile['Recovered'] = dataFile['Recovered'].map({'Yes': 1, 'No': 0})
dataFile['Gender'] = dataFile['Gender'].map({'Female': 1, 'Male': 0})
dataFile['Hospital_status'] = dataFile['Hospital_status'].map({'Hospitalized but not in ICU': 1, 'Not Hospitalized': 0})
dataFile['Asymptomatic'] = dataFile['Asymptomatic'].map({'Yes': 1, 'No': 0})

# Grouping the different columns with the Death column and getting the average
deathRateByGender = dataFile.groupby('Gender')['Death'].mean().sort_values(ascending=False)*100
deathRateByAge = dataFile.groupby('Age_group')['Death'].mean()*100
deathRateByRegion = dataFile.groupby('Region')['Death'].mean()*100
recoveryByHospitalStatus = dataFile.groupby('Hospital_status')['Recovered'].mean()*100
deathRateByOccupation = dataFile.groupby('Occupation')['Death'].mean().sort_values(ascending=False)*100
deathRateByAsymptomatic = dataFile.groupby('Asymptomatic')['Death'].mean().sort_values(ascending=False)*100

# Creating the subplots
fig, axs = matplot.subplots(3, 2, figsize=(18, 12))
matplot.subplots_adjust(wspace=0.650, hspace=0.650)

# Subplot at the location 0, 0 in the screen
deathRateByGender.plot(kind='bar', color=['blue', 'darkviolet'], ax=axs[0, 0])
axs[0, 0].set_title('Death rate by gender')
axs[0, 0].set_xlabel('Gender (0 = Male, 1 = Female)')
axs[0, 0].set_ylabel('Death rate %')

# Subplot at the location 0, 1 in the screen
deathRateByAge.plot(kind='bar', color='lightseagreen', ax=axs[0, 1])
axs[0, 1].set_title('Death rate by age group')
axs[0, 1].set_xlabel('Age group')
axs[0, 1].set_ylabel('Death rate %')

# Subplot at the location 1, 0 in the screen
deathRateByRegion.plot(kind='barh', color=['green', 'deepskyblue', 'darkturquoise', 'darksalmon'], ax=axs[1, 0])
axs[1, 0].set_title('Death rate by region')
axs[1, 0].set_xlabel('Death rate %')
axs[1, 0].set_ylabel('Region')

# Subplot at the location 1, 1 in the screen
deathRateByOccupation.plot(kind='barh', color=['crimson', 'coral', 'gold'], ax=axs[1, 1])
axs[1, 1].set_title('Death rate by occupation')
axs[1, 1].set_xlabel('Death rate %')
axs[1, 1].set_ylabel('Occupation')

# Subplot at the location 2, 0 in the screen
deathRateByAsymptomatic.plot(kind='bar', color=['green', 'darkred'], ax=axs[2, 0])
axs[2, 0].set_title('Death rate by asymptomatic')
axs[2, 0].set_xlabel('Asymptomatic (0 = No, 1 = Yes)')
axs[2, 0].set_ylabel('Death rate %')

# Subplot at the location 2, 1 in the screen
recoveryByHospitalStatus.plot(kind='bar', color=['green', 'darkred'], ax=axs[2, 1])
axs[2, 1].set_title('Recovery rate by hospitalization')
axs[2, 1].set_xlabel('Hospitalized (0.0 = No, 1.0 = Yes)')
axs[2, 1].set_ylabel('Recovery rate %')

# Simplified insights figure (four easy-to-read panels)
hospital_status_labels = {0: 'Not Hospitalized', 1: 'Hospitalized (no ICU)'}
asymptomatic_labels = {0: 'Asymptomatic = No', 1: 'Asymptomatic = Yes'}

fig_insights, axes_insights = matplot.subplots(2, 2, figsize=(18, 12))
fig_insights.subplots_adjust(wspace=0.35, hspace=0.45)

# (1) Case mix by age group for context
ax_age_cases = axes_insights[0, 0]
age_order = deathRateByAge.index
age_case_counts = dataFile['Age_group'].value_counts().reindex(age_order, fill_value=0)
ax_age_cases.bar(age_case_counts.index, age_case_counts.values, color='#64b5f6')
ax_age_cases.set_title('Case count by age group')
ax_age_cases.set_xlabel('Age group')
ax_age_cases.set_ylabel('Number of cases')
ax_age_cases.tick_params(axis='x', rotation=45)
for idx, value in enumerate(age_case_counts.values):
    ax_age_cases.text(idx, value + 0.5, f'{int(value)}', ha='center', va='bottom', fontsize=9)

# (2) Outcome mix by hospitalization status (stacked %)
ax_hosp_mix = axes_insights[0, 1]
hospital_outcome = (
    dataFile.groupby('Hospital_status')['Death']
    .value_counts(normalize=True)
    .unstack()
    .reindex(index=[0, 1], columns=[0, 1], fill_value=0)
)
hospital_outcome.index = [hospital_status_labels[idx] for idx in hospital_outcome.index]
hospital_outcome.columns = ['No death', 'Death']
hospital_outcome.plot(
    kind='bar',
    stacked=True,
    ax=ax_hosp_mix,
    color=['#81c784', '#e57373']
)
ax_hosp_mix.set_title('Outcomes within hospitalization status')
ax_hosp_mix.set_xlabel('Hospitalization status')
ax_hosp_mix.set_ylabel('Share of cases')
ax_hosp_mix.yaxis.set_major_formatter(PercentFormatter(1))
ax_hosp_mix.legend(loc='upper right')
ax_hosp_mix.grid(axis='y', linestyle='--', alpha=0.4)

# (3) Running death rate with 30-case rolling mean
ax_running = axes_insights[1, 0]
cases_sorted = dataFile.sort_values('Case identifier number')
case_numbers = cases_sorted['Case identifier number']
cumulative_deaths = cases_sorted['Death'].cumsum()
case_index = np.arange(1, len(cases_sorted) + 1)
cumulative_rate = (cumulative_deaths / case_index) * 100
rolling_mean = cases_sorted['Death'].rolling(window=30, min_periods=1).mean() * 100
ax_running.plot(case_numbers, cumulative_rate, label='Cumulative death rate', color='black', linewidth=2)
ax_running.plot(case_numbers, rolling_mean, label='30-case rolling mean', color='royalblue', linewidth=2)
ax_running.set_title('Running death rate (by case order)')
ax_running.set_xlabel('Case identifier number')
ax_running.set_ylabel('Death rate')
ax_running.yaxis.set_major_formatter(PercentFormatter(100))
ax_running.grid(axis='both', linestyle='--', alpha=0.3)
ax_running.legend(loc='lower right')

# (4) Outcome mix by asymptomatic status
ax_asym_mix = axes_insights[1, 1]
asym_outcome = (
    dataFile.groupby('Asymptomatic')['Death']
    .value_counts(normalize=True)
    .unstack()
    .reindex(index=[0, 1], columns=[0, 1], fill_value=0)
)
asym_outcome.index = [asymptomatic_labels[idx] for idx in asym_outcome.index]
asym_outcome.columns = ['No death', 'Death']
asym_outcome.plot(
    kind='bar',
    stacked=True,
    ax=ax_asym_mix,
    color=['#a5d6a7', '#ef9a9a']
)
ax_asym_mix.set_title('Outcomes within asymptomatic groups')
ax_asym_mix.set_xlabel('Asymptomatic status')
ax_asym_mix.set_ylabel('Share of cases')
ax_asym_mix.yaxis.set_major_formatter(PercentFormatter(1))
ax_asym_mix.legend(loc='upper right')
ax_asym_mix.grid(axis='y', linestyle='--', alpha=0.4)

fig_insights.tight_layout()

# Display all the subplots on one screen
matplot.show()
