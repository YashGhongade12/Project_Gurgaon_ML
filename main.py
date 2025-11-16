# See This Video one more time for concept clear and how to run the code and see the whole explanation for this code from ChatGpt kala ka bhau.Tula main_old.py code kala tr ha wala code kalela bhau.
# You have to run this code 2 time for Model Train and for Inference and 3rd time it will run only Inference it will not waste time in Training Model
# Ha code run karat ashel tr pkl file's delete kr input.csv file and output.csv file also and fresh run it ok ane input.csv file che copy kar ane input.csv madhna median_house_value ch column remove kr ane save kr file, pkl file already asel tr Inference Run hoil First Time run kartana asa karaycha
# So, Locally I will create the copy of input.csv file and original input.csv i will remove the median_house_value column on first run cuz, Afterwards i will compare the results of output.csv file with input.csv copy i.e I will compare the median_house_value from input.csv copy and generated output.csv file
# When model and pipeline file is exist and when u run the code it will directly run a Inference and It will create the output.csv file Then compare the output.csv file and copy of input.csv file and see the Accuray by seeing the median_house_value

import os
import joblib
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

# This File will create by a joblib and also read basically hum model banayengi aur use pickel karenge jab maan chahe aap read write kar sakti ho same for pipeline
# But, Why we are creating a pkl file cuz incoming data ayega that will be a RAW data not applying any kind off Imputer,Scaler,OneHotEncoder,Pipeline So, For that we create a pipeline.pkl
MODEL_FILE = "model.pkl"
PIPELINE_FILE = "pipeline.pkl"

# Now, We'll create a function that will return a full_pipeline
def build_pipeline(num_attribs,cat_attribs):
    # For numerical columns
    num_pipline = Pipeline([
        ("imputer",SimpleImputer(strategy="median")),
        ("scaler",StandardScaler())
    ])

    # For categorical columns
    cat_pipline = Pipeline([
        ("onehot",OneHotEncoder(handle_unknown="ignore")),
    ])

    # construct the Full Pipeline
    full_pipeline = ColumnTransformer([
        ("num", num_pipline, num_attribs),
        ("cat", cat_pipline, cat_attribs)
    ])

    return full_pipeline


# Now, If MODEL_FILE doesn't exist we have to train the model
if not os.path.exists(MODEL_FILE):
    # Let's Train The Model
    housing = pd.read_csv("housing.csv")

    # Create Startified test set
    housing['income_cat'] = pd.cut(housing['median_income'],
                                    bins=[0.0,1.5,3.0,4.5,6.0,np.inf],
                                    labels=[1,2,3,4,5])

    split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)

    for train_index, test_index in split.split(housing, housing['income_cat']):
        housing.loc[test_index].drop("income_cat", axis=1).to_csv("input.csv",index=False) # This will Transfer 20% Test data in a input.csv file we are not storing in a variable.Ane mng khalch data train honr mahnun first he step keli
        housing = housing.loc[train_index].drop("income_cat", axis=1) # We have taken directly a training data Cuz, We are training a model Bro!! Ignore Test Set variable changed to housing
        # strat_test_set = housing.loc[train_index].drop("income_cat", axis=1)


    # Seperate labels and features respectively
    housing_labels = housing["median_house_value"].copy()
    housing_features = housing.drop("median_house_value", axis=1)

    # List the numerical and categorical columns/Attributes (kind off making seperate)
    num_attribs = housing_features.drop("ocean_proximity", axis=1).columns.tolist()
    cat_attribs = ["ocean_proximity"]

    # In above build_pipeline function i pass the 2 attribute i.e num_attribs,cat_attribs
    pipeline = build_pipeline(num_attribs,cat_attribs) # Don't use here variable name as " Pipeline " capital P don't use cuz, This is a python method name it will crash the code
    # print(housing_features)
    housing_prepared = pipeline.fit_transform(housing_features) # Don't use a capital p for pipeline cuz, It is a python method it will crash the code
    # print(housing_prepared)

    # Now, We'll Train The Model By Using a RandomForestRegressor()
    model = RandomForestRegressor(random_state=42)
    model.fit(housing_prepared,housing_labels)

    joblib.dump(model, MODEL_FILE) # model ko MODEL_FILE mein Dump Karega and MODEL_FILE is model.pkl , Same with pipeline also
    joblib.dump(pipeline, PIPELINE_FILE)
    print("Model is Train Congrats!!!")

else:
    # Let's do inference/prediction when model file exist
    model = joblib.load(MODEL_FILE)
    pipeline = joblib.load(PIPELINE_FILE)

    input_data = pd.read_csv('input.csv')
    transformed_input = pipeline.transform(input_data)
    predictions = model.predict(transformed_input)
    input_data['median_house_value'] = predictions # input_data = input.csv = ek column add honr median_house_value ch taychy madhe predictions all add honr ane sagla data output.csv madhe jnr 

    input_data.to_csv("output.csv",index=False)
    print("Inference is completed, results saved to output.csv Enjoy!!!")


# How code runs and how to run it: 
# Go Through Following Steps

# First delete the files like output.csv,input.csv,input.csv copy,pkl files
# Then, Fresh run the code
# In 1st Run it will create the input.csv file and model will train and pkl files will create by joblib
# Then, Make the copy of input.csv file and from original input.csv file drop the median_house_value column from xlsheet manually
# And In 2nd run model is already train now it will run the Inference part only and generate the output.csv file
# Then u can compare the median_house_value from output.csv and from input.csv copy file Then, You can see the accuracy of the RandomForestRegressor model Wowwww!! 
# This is how I successfully done the my 1st Typical ML project Predicting Gurgaon house prices actually it is California House Prices...

# Now, You can push this file on Github, Only This file not the folder Project_Gurgaon ok,that set.