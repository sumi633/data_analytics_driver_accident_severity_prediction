import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


df = pd.read_csv('accidents_india.csv')
print(df.head())
df.isna()
print(pd.unique(df['Accident_Severity']))
df.dropna(inplace = True)
df.columns[df.isna().any()]
print(pd.unique(df['Accident_Severity']))


day_of_week_counts = df['Day_of_Week'].value_counts()
days_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
day_of_week_counts = day_of_week_counts.reindex(days_order) # The reindex method in pandas is used to change the order of the elements in a Series or DataFrame along a particular axis. It returns a new object with the data conformed to a new index.
plt.figure(figsize=(10, 6))
sns.barplot(x=day_of_week_counts.index, y=day_of_week_counts, palette='viridis')
plt.title('Accidents by Day of the Week')
plt.xlabel('Day of the Week')
plt.ylabel('Number of Accidents')
plt.show()

plt.figure(figsize=(8, 8))
df['Accident_Severity'].value_counts().plot.pie(autopct='%1.1f%%', startangle=140, colors=sns.color_palette("Set2"))
plt.title('Accident Severity Distribution')
plt.ylabel('')
plt.show()


#Are there differences in accident severity based on the day of the week?
severity_counts = df.groupby('Day_of_Week')['Accident_Severity'].value_counts().unstack().fillna(0)
severity_counts.plot(kind='bar', stacked=True, color=['#ff9999', '#66b3ff'])
plt.title('Accident Severity by Day of the Week')
plt.xlabel('Day of Week')
plt.ylabel('Number of Accidents')
plt.xticks(rotation=45)
plt.show()

# Example 1: Count Plot
plt.figure(figsize=(8, 6))
sns.countplot(x='Sex_Of_Driver', hue='Accident_Severity', data=df)
plt.title('Count Plot of Sex_of_driver and Accident_severity')
plt.show()

sns.countplot(data=df, x='Light_Conditions', order=df['Light_Conditions'].value_counts().index, palette="Set1")
plt.xlabel("Light Conditions")
plt.ylabel("Number of Accidents")
plt.title("Relationship between Light Conditions and Number of Accidents")
plt.xticks(rotation=45)
plt.show()
