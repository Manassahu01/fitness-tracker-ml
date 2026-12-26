import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error,r2_score
from pathlib import Path
p=Path(__file__).parent
a=pd.read_csv(p/'exercise.csv');b=pd.read_csv(p/'calories.csv');print('rows:',len(a),len(b),'unique ids:',a.User_ID.nunique(),b.User_ID.nunique(),flush=True)
d=a.merge(b,on='User_ID',validate='one_to_one');d['BMI']=round(d.Weight/(d.Height/100)**2,2);d['Gender_male']=d.Gender.str.lower().eq('male').astype(int)
f=['Gender_male','Age','BMI','Duration','Heart_Rate','Body_Temp'];d=d.drop_duplicates(subset=f+['Calories']);print('distinct model rows',len(d),flush=True);tr,te=train_test_split(d,test_size=.2,random_state=1)
m=RandomForestRegressor(n_estimators=1000,max_depth=6,max_features=3,random_state=42,n_jobs=2).fit(tr[f],tr.Calories)
for name,v in [('train',tr),('test',te)]:
 pred=m.predict(v[f]);print(name,len(v),'mae',mean_absolute_error(v.Calories,pred),'r2',r2_score(v.Calories,pred),flush=True)
print('duplicates',d.duplicated(subset=f+['Calories']).sum(),flush=True)
print('identical feature/target rows across split',len(tr.merge(te,on=f+['Calories'])),flush=True)
print('Note: one random split does not establish real-world accuracy or eliminate leakage.',flush=True)
