import matplotlib.pyplot as matplot
import pandas as pd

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

# Display all the subplots on one screen
matplot.show()