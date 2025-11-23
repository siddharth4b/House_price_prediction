# Data cleaning and Model testing

import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import cross_val_score

#load dataset
housing = pd.read_csv('housing.csv')

#2 create a stratified dataset

housing['income_cat'] = pd.cut(housing['median_income'],
                                  bins=[0.0, 1.5 , 3.0 , 4.5 , 6.0, np.inf],
                                  labels=[1,2,3,4,5] )

split = StratifiedShuffleSplit(n_splits=1 , test_size=0.2 , random_state=42)

for train_index, test_index in split.split(housing , housing['income_cat']):
    strat_train_set = housing.loc[train_index].drop('income_cat', axis= 1)
    strat_test_set = housing.loc[test_index].drop('income_cat', axis=1)

# we will work on the copy of training data
housing = strat_train_set.copy()

#seperate features and lables

housing_labels = housing['median_house_value'].copy()
housing = housing.drop('median_house_value', axis=1)
# print(housing , housing_labels)
 
# seperate numerical and catagorical colimns
num_attribs = housing.drop("ocean_proximity" , axis=1).columns.tolist()
cat_attribs = ["ocean_proximity"]

#numerical pipeline
num_pipline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler()),
])
#catagorical  pipeline
cat_pipline = Pipeline([
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

#construct full pipeline

full_pipeline = ColumnTransformer([
    ('num', num_pipline, num_attribs),
    ('cat', cat_pipline , cat_attribs)
])

# transform data
housing_prepared = full_pipeline.fit_transform(housing)

print(housing_prepared.shape)

## train the model 

#linear regrassion model

lin_reg = LinearRegression()
lin_reg.fit(housing_prepared,housing_labels)
lin_preds = lin_reg.predict(housing_prepared)
# lin_rmse= root_mean_squared_error(housing_labels,lin_preds)
lin_rmse= -cross_val_score(lin_reg,housing_prepared,housing_labels,scoring="neg_root_mean_squared_error" , cv=10)
print(pd.Series(lin_rmse).describe())

# Decision treg
dis_reg = DecisionTreeRegressor()
dis_reg.fit(housing_prepared,housing_labels)
dis_preds = dis_reg.predict(housing_prepared)
#dis_rmse= root_mean_squared_error(housing_labels,dis_preds)
dis_rmse = -cross_val_score(dis_reg,housing_prepared,housing_labels, scoring="neg_root_mean_squared_error" , cv=10)

print(pd.Series(dis_rmse).describe())

# random forest
random_reg = RandomForestRegressor()
random_reg.fit(housing_prepared,housing_labels)
random_preds = random_reg.predict(housing_prepared)
random_rmse= -cross_val_score(random_reg,housing_prepared,housing_labels,scoring="neg_root_mean_squared_error" , cv=10)
print(pd.Series(random_rmse).describe())


