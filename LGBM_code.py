#!/usr/bin/env python
# coding: utf-8

# # LGBM Fold 1: Train 1981-2004, Validation: 2005-2006, Test: 2007-2008

# In[4]:


#### Import libraries

import numpy as np
import pandas as pd
from sklearn.metrics import root_mean_squared_error
import mat73
import optuna
from tqdm import tqdm
import scipy.io as sio
from lightgbm import LGBMRegressor



# In[18]:


# Load forecast and observation data

forecasts = xr.open_dataset('model_output.nc')['ws10']

ws10_for = np.reshape(np.array(forecasts.transpose("lat", "lon", "year", "season_doy")), [36, 36, 4392])

ws10_obs = sio.loadmat("jra_ind.mat")['ws10']

# In[ ]:

# Apply padding to outermost boundary

from scipy.ndimage import distance_transform_edt

def fill_nearest(a):
    a = a.copy()
    mask = np.isnan(a)
    if not mask.any():
        return a
    # indices of the nearest non-NaN neighbour for each NaN cell
    idx = distance_transform_edt(mask, return_distances=False, return_indices=True)
    return a[tuple(idx)]

ws10_obs = fill_nearest(ws10_obs)     # arr: (lat, lon, time) or any 3-D shape
ws10_for = fill_nearest(ws10_for)     # arr: (lat, lon, time) or any 3-D shape


# In[ ]:


# Datetime array for JJAS 1981-2017

time = pd.date_range(start = "1981-06-01", end = "2019-09-30")
time = time[time.month.isin([6, 7, 8, 9])]

print('Datetime array created')


# Using year as a feature vector and cyclic encoding of date

year = time.year
sin_doy = np.sin(2*np.pi*time.dayofyear/365)   # sin of day of year
cos_doy = np.cos(2*np.pi*time.dayofyear/365)   # cos of day of year




# In[ ]:


# Creating multiple dataframes for predictor and target to train, validate, and test an LGBM regressor
# and store in a dictionary

x_df_train = {}
y_df_train = {}

x_df_val = {}
y_df_val = {}

x_df_test = {}
y_df_test = {}

for i in range(35):
    for j in range(35):


        # Dataframes for training period: 1981-2004

        df1_train = pd.DataFrame({'Year': year[0:2928], 'Sin_day_of_year': sin_doy[0:2928],'Cos_day_of_year': cos_doy[0:2928],'Raw': ws10_for[i,j,0:2928]})
        df2_train = pd.DataFrame({'Obs': ws10_obs[i,j,0:2928]})

        x_df_train[i,j] = df1_train
        y_df_train[i,j] = df2_train

        # Dataframes for validation period: 2005-2006

        df1_val = pd.DataFrame({'Year': year[2928:3172], 'Sin_day_of_year': sin_doy[2928:3172],'Cos_day_of_year': cos_doy[2928:3172],'Raw': ws10_for[i,j,2928:3172]})
        df2_val = pd.DataFrame({'Obs': ws10_obs[i,j,2928:3172]})

        x_df_val[i,j] = df1_val
        y_df_val[i,j] = df2_val


        # Dataframes for testing period: 2007-2008

        df1_test = pd.DataFrame({'Year': year[3172:3416], 'Sin_day_of_year': sin_doy[3172:3416], 'Cos_day_of_year': cos_doy[3172:3416], 'Raw': ws10_for[i,j,3172:3416]})
        df2_test = pd.DataFrame({'Obs': ws10_obs[i,j,3172:3416]})

        x_df_test[i,j] = df1_test
        y_df_test[i,j] = df2_test




# In[ ]:


# Objective function for Optuna to minimize

def objective(trial):

    # Hyperparameter search space
    n_estimators = trial.suggest_int('n_estimators', 10, 1500)
    max_depth = trial.suggest_int('max_depth', 1, 100)


    # Continuous parameters with distributions
    learning_rate = trial.suggest_float('learning_rate', 0.01, 0.6, log=True)
    subsample = trial.suggest_float('subsample', 0.2, 0.9, step=0.1)
    colsample_bytree = trial.suggest_float('colsample_bytree', 0.2, 0.9, step=0.1)
    reg_lambda = trial.suggest_categorical('reg_lambda', [0.3, 0.5, 0.8, 1])
    num_leaves = trial.suggest_int('num_leaves', 2, 100)
    min_samples_leaf = trial.suggest_int('min_samples_leaf', 1, 10)

    # Fixed parameters
    objective = 'regression'



    # Your model training code here
    lgbm = LGBMRegressor(
         n_estimators=n_estimators,
         max_depth=max_depth,
         learning_rate=learning_rate,
         subsample=subsample,
         colsample_bytree=colsample_bytree,
         reg_lambda=reg_lambda,
         objective=objective,
         num_leaves=num_leaves,
         min_samples_leaf=min_samples_leaf
      )



    model = lgbm.fit(x_df_train[i,j], np.array(y_df_train[i,j]).ravel())
    y_pred = model.predict(x_df_val[i,j])
    rmse = root_mean_squared_error(y_df_val[i,j], y_pred)

    return rmse



# In[ ]:


# Fitting a LGBM regressor


gp_models = {}                # To store models for individual grid points

for i in tqdm(range(36)):
    for j in tqdm(range(36)):

        study = optuna.create_study(direction = 'minimize')
        study.optimize(objective, n_trials = 50)
        best_lgbm = LGBMRegressor(
            n_estimators = study.best_params['n_estimators'],
            max_depth = study.best_params['max_depth'],
            learning_rate = study.best_params['learning_rate'],
            subsample = study.best_params['subsample'],
            colsample_bytree = study.best_params['colsample_bytree'],
            reg_lambda = study.best_params['reg_lambda'],
            n_jobs = -1
            )

        print(f'{i}_{j} DONE')
        gp_models[i,j] = best_lgbm
    print(f'{i}_{j} done.')


# Generating predictions on test data


gp_calibrated = {}           # To store validations for individual grid points

for i in range(36):
    for j in range(36):

        best_model = gp_models[i,j]
        best_model.fit(x_df_train[i,j], np.array(y_df_train[i,j]).ravel())
        gp_calibrated[i,j] = best_model.predict(x_df_test[i,j])

    print(f'{i}_{j} DONE')


# In[ ]:


# Reshape calibrated forecasts

gp_calibrated = list(gp_calibrated.values())
gp_calibrated = np.array(gp_calibrated)



# Reshape for visualisation

gp_calibrated_re = gp_calibrated.reshape(36,36,244)

# Create dict

dict = {}
dict['gp_lgbm_cal'] = gp_calibrated_re


# In[ ]:


# Export to .mat file

from scipy.io import savemat

savemat('lgbm_calibrated_forecast_2007_2008.mat', dict)



