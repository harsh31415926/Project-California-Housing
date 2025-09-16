import pandas as pd 
import numpy as np 
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import cross_val_score

# 1. Load the dataset 
housing = pd.read_csv('housing_dataset.csv')

# 2. Create Stratified test set 
housing['income_cat'] = pd.cut(housing['median_income'],
                               bins = [0.0,1.5,3.0,4.5,6.0,np.inf],
                               labels = [1,2,3,4,5])

split = StratifiedShuffleSplit(n_splits=1 , test_size=0.2 , random_state=7)

for train_index , test_index in split.split(housing , housing['income_cat']):
    strat_train_set = housing.loc[train_index].drop('income_cat' , axis = 1)
    strat_test_set = housing.loc[test_index].drop('income_cat' , axis = 1)
    
# We will work on the copy of the data 
housing = strat_train_set.copy()

# 3. seperate features and labels
housing_labels = housing['median_house_value'].copy()
housing = housing.drop(labels = 'median_house_value' , axis = 1)

# 4. Seperate numerical and categorical columns 
num_attribs = housing.drop('ocean_proximity' , axis = 1).columns.tolist()
cat_attribs = ['ocean_proximity']

# 5. Let's make a pipeline for Numericals Columns 

num_pipeline = Pipeline([
    ('imputer' , SimpleImputer(strategy='median')),
    ('scaler' , StandardScaler())
])

cat_pipeline = Pipeline([
    ('one_hot' ,OneHotEncoder(handle_unknown = 'ignore'))
])

# 6. Construct full pipeline 

full_pipeline = ColumnTransformer([
    ('num' , num_pipeline  , num_attribs),
    ('cat' , cat_pipeline , cat_attribs)
])

# 7. transform the Data 
housing_prepared = full_pipeline.fit_transform(housing)
print(housing_prepared.shape)

# 8. Train the model 

# Linear Regression Model
lin_reg = LinearRegression()
lin_reg.fit(housing_prepared , housing_labels)
lin_preds = lin_reg.predict(housing_prepared)
lin_rmse = root_mean_squared_error(housing_labels , lin_preds)
print(f'The rmse for Linear Regression is ')
lin_rmses_cross = -cross_val_score(lin_reg , housing_prepared, housing_labels ,scoring = 'neg_root_mean_squared_error' , cv = 10 )
print(pd.Series(lin_rmses_cross).mean())

# Decision Tree Regressor
dec_reg = DecisionTreeRegressor()
dec_reg.fit(housing_prepared , housing_labels)
dec_preds = dec_reg.predict(housing_prepared)
dec_rmse = root_mean_squared_error(housing_labels , dec_preds)
print(f'The rmse for Decesion Tree regressor is ')
dec_rmses_cross = -cross_val_score(dec_reg , housing_prepared, housing_labels ,scoring = 'neg_root_mean_squared_error' , cv = 10 )
print(pd.Series(dec_rmses_cross).mean())

#  Random Forest Regressor
rf_reg =  RandomForestRegressor()
rf_reg.fit(housing_prepared , housing_labels)
rf_preds = rf_reg.predict(housing_prepared)
rf_rmse = root_mean_squared_error(housing_labels , rf_preds)
print(f'The rmse for Random Forest Regressor is ')
rf_rmses_cross = -cross_val_score(rf_reg , housing_prepared, housing_labels ,scoring = 'neg_root_mean_squared_error' , cv = 10 )
print(pd.Series(rf_rmses_cross).mean())