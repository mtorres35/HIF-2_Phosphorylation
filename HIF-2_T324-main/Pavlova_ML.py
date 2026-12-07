import pandas as pd
import sys 
interface = 1
print("Reading input features for interface {} ...".format(interface))
df_P1 = pd.read_csv("Data/hP1_i{}.csv".format(interface))
df_P2 = pd.read_csv("Data/hP2_i{}.csv".format(interface))
df_P3 = pd.read_csv("Data/hP3_i{}.csv".format(interface))
df_P4 = pd.read_csv("Data/hP4_i{}.csv".format(interface))
df_P5 = pd.read_csv("Data/hP5_i{}.csv".format(interface))

df_1 = pd.read_csv("Data/h1_i{}.csv".format(interface))
df_2 = pd.read_csv("Data/h2_i{}.csv".format(interface))
df_3 = pd.read_csv("Data/h3_i{}.csv".format(interface))
df_4 = pd.read_csv("Data/h4_i{}.csv".format(interface))
df_5 = pd.read_csv("Data/h5_i{}.csv".format(interface))

hP1 = list(df_P1.columns)
hP2 = list(df_P2.columns)
hP3 = list(df_P3.columns)
hP4 = list(df_P4.columns)
hP5 = list(df_P5.columns)

h1 = list(df_1.columns)
h2 = list(df_2.columns)
h3 = list(df_3.columns)
h4 = list(df_4.columns)
h5 = list(df_5.columns)


d = [hP1, hP2, hP3, hP4, hP5, h1, h2, h3, h4, h5]
shared_indices = list(set.intersection(*map(set,d)))

### Import all the necessary modules 
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.utils import resample

import os
import sys
import time

from sklearn.metrics import recall_score,accuracy_score,confusion_matrix, f1_score, precision_score, auc,roc_auc_score,roc_curve, precision_recall_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from sklearn.utils import resample
from sklearn.model_selection import GridSearchCV,train_test_split
from sklearn.metrics import (recall_score,accuracy_score,confusion_matrix, f1_score, precision_score, auc,roc_auc_score,roc_curve, precision_recall_curve,classification_report)


from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import (RandomForestClassifier,GradientBoostingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.gaussian_process import GaussianProcessClassifier


# Write file containing shared indices respairs in the comma format 
fout = open("respair_nums_{}.csv".format(interface), "w")

for i in range(len(shared_indices)): 
    chaina = shared_indices[i].split("-")[0].strip("R")
    chainb = shared_indices[i].split("-")[1].strip("S")
    fout.write("{},{}\n".format(int(chaina),int(chainb)))

fout.close()    

array = pd.read_csv("respair_nums_{}.csv".format(interface), header=None)

hifP_1 = df_P1[shared_indices]
hifP_2 = df_P2[shared_indices]
hifP_3 = df_P3[shared_indices]
hifP_4 = df_P4[shared_indices]
hifP_5 = df_P5[shared_indices]

hif_1 = df_1[shared_indices]
hif_2 = df_2[shared_indices]
hif_3 = df_3[shared_indices]
hif_4 = df_4[shared_indices]
hif_5 = df_5[shared_indices]

hifP_1_pairs = pd.read_csv("respair_nums_{}.csv".format(interface), dtype=int, header=None )
hif_1_pairs = pd.read_csv("respair_nums_{}.csv".format(interface), dtype=int, header=None )
hifP_1_pairs = hifP_1_pairs.values
hif_1_pairs = hif_1_pairs.values

## Create concatenated data frame 
df = pd.DataFrame(np.concatenate((hifP_1, hifP_2, hifP_3, hifP_4, hifP_5, hif_1, hif_2, hif_3, hif_4, hif_5),axis=0))
print("Shape of dataframe: {}".format(df.shape))

## Convert from nm to Å
df = df*10 

## Take inverse to more intuitively quantify residue importance
df = 1/df

## Standardize the pairwise distances such that each feature has a mean of 0 and a standard deviation of 1 
df_scaled = (df-df.mean(axis=0))/df.std(axis=0)

## Add a column to our dataframe that contains a label associating each row with either Holo_P (1) or Holo 
num_runs_each = 500
row_bound = num_runs_each*5 
df_scaled['hif'] = 'hif'
df_scaled.iloc[:row_bound, -1] = 1
df_scaled.iloc[row_bound:, -1] = 2

# Address multicolinearity: Pull out all features from the dataframe (everything except for the last ID column)

features_pre = df_scaled.iloc[:,:-1]
# print('# of features before drop:', features_pre.shape[1]+1) 

# Create correlation matrix of Data 
corr_matrix_before = features_pre.corr(min_periods=1).abs()

#set a cutoff threshold (usually 0.9 or 0.85)

cutoff = 0.9

#RF------------------------------
############################################

RF_tuned_params = {'max_depth': 60,
                   'max_features': 50,
                   'min_samples_leaf': 1,
                   'n_estimators': 500,
                   'n_jobs': -1,
                   'random_state': 42
                  }

RF = RandomForestClassifier(random_state=42,n_jobs=-1).set_params(**RF_tuned_params)
#RF------------------------------
############################################

#LR------------------------------
############################################

LR_tuned_params = {'C': 1, 
                   'penalty': 'l1',
                   'solver': 'liblinear'
                  }

LR = LogisticRegression(random_state = 42).set_params(**LR_tuned_params)

#LR------------------------------
###########################################

#MLP-----------------------------
############################################
MLP = MLPClassifier(hidden_layer_sizes = (55), activation = 'relu', solver = 'adam', max_iter= 1000)


#RF------------------------------
############################################

RF_tuned_params = {'max_depth': 60,
                   'max_features': 50,
                   'min_samples_leaf': 1,
                   'n_estimators': 500,
                   'n_jobs': -1,
                   'random_state': 42
                  }

RF = RandomForestClassifier(random_state=42,n_jobs=-1).set_params(**RF_tuned_params)
#RF------------------------------
############################################

#LR------------------------------
############################################

LR_tuned_params = {'C': 1, 
                   'penalty': 'l1',
                   'solver': 'liblinear'
                  }

LR = LogisticRegression(random_state = 42).set_params(**LR_tuned_params)

#LR------------------------------
###########################################

#MLP-----------------------------
############################################
MLP = MLPClassifier(hidden_layer_sizes = (55), activation = 'relu', solver = 'adam', max_iter= 1000)

def sum_elements(i_array):
    #calculate residue importance
    
    resid = []
    for i in i_array:
        if i[0] not in resid:
            resid.append(i[0]) #get array of residues with no repeats
    import_sum = []
    for i in resid:
        su = 0
        for j in i_array:
            if j[0] == i:
                su = su + j[1]
        import_sum.append([i,su])
    import_sum = np.array(import_sum)
    xmax, ymax = import_sum.max(axis=0)
    import_sum[:,1] /= ymax
    import_sum = import_sum[import_sum[:,0].argsort()]
    return import_sum

def sum_elements_respairs(i_array):
    #calculate residue importance
    
    resid = []
    for i in i_array:
        print(i)
        if i[0] not in resid:
            resid.append(i[0]) #get array of residues with no repeats
    import_sum = []
    for i in resid:
        su = 0
        for j in i_array:
            if j[0] == i:
                su = su + j[1]
        import_sum.append([i,su])
    import_sum = np.array(import_sum)
    xmax, ymax = import_sum.max(axis=0)
    import_sum[:,1] /= ymax
    import_sum = import_sum[import_sum[:,0].argsort()]
    return import_sum

# Get start and stop for HIF and ARNT residues under study 
hif_start,hif_stop = pd.DataFrame(hif_1_pairs)[1].min(), pd.DataFrame(hif_1_pairs)[1].max()
arnt_start,arnt_stop = pd.DataFrame(hif_1_pairs)[0].min(), pd.DataFrame(hif_1_pairs)[0].max()

#create dfs to store per-residue importance results from the ML algorithms
LR_impo_res_hifP = pd.DataFrame(columns = range(hif_start,hif_stop+1))
RF_impo_res_hifP = pd.DataFrame(columns = range(hif_start,hif_stop+1))
mlp_impo_res_hifP = pd.DataFrame(columns = range(hif_start,hif_stop+1))

LR_impo_res_hif = pd.DataFrame(columns = range(hif_start,hif_stop+1))
RF_impo_res_hif = pd.DataFrame(columns = range(hif_start,hif_stop+1))
mlp_impo_res_hif = pd.DataFrame(columns = range(hif_start,hif_stop+1))


LR_impo_res_arnt = pd.DataFrame(columns = range(arnt_start,arnt_stop+1))
RF_impo_res_arnt = pd.DataFrame(columns = range(arnt_start,arnt_stop+1))
mlp_impo_res_arnt = pd.DataFrame(columns = range(arnt_start,arnt_stop+1))


#shuffle corr_matrix
arr = np.arange(len(df_scaled.columns)-1)
#there are other functions/method for shuffling these rows, free free to use any that you prefer and compare the results
np.random.shuffle(arr) 
corr_matrix = corr_matrix_before.iloc[arr,arr]

#select upper triangle of correlation matrix
upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))

#drop highly correlated features based on set threshold
to_drop = [column for column in upper.columns if any(upper[column] > cutoff)]
df_dropped = df_scaled.drop(columns = to_drop)

import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)
print("Training Logistic Regression ...")
for run in range(0,20):

    #correlation matrix shuffling and dropping

    #shuffle corr_matrix
    arr = np.arange(len(df_scaled.columns)-1)
    np.random.shuffle(arr)
    corr_matrix = corr_matrix_before.iloc[arr,arr]
    
    #select upper triangle of correlation matrix
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    
    #drop highly correlated features based on set threshold
    to_drop = [column for column in upper.columns if any(upper[column] > cutoff)]
    df_dropped = df_scaled.drop(columns = to_drop)
    
    ########LR part
    X = df_dropped.iloc[:,:-1]
    y = df_dropped['hif']
    
    X, y = X.to_numpy(),y.to_numpy()
    
    df_lr_coef = pd.DataFrame(columns = df_dropped.columns[:-1])
    
    X_train, X_test, y_train, y_test = train_test_split(X,y,test_size = 0.20, random_state = 42) #same random_state as previous GS
    
    for rndm_state in range(0,1) :
        X_train_resampl,y_train_resampl = resample(X_train,y_train, n_samples=len(X_train), random_state= rndm_state)
    
        y_train_resampl=y_train_resampl.astype('int')
        #create a dataframe to store test set performance
        f1,prec,recall,acc,ROC_AUC,conf = ([],[],[],[],[],[])
        
        #evaluate the performance of LR, hyperparameters were tuned for an accuracy of 1
        model_name = 'LR'
        clf = eval(model_name)
        clf.fit(X_train_resampl, y_train_resampl.ravel())
        df_lr_coef = pd.concat([df_lr_coef, pd.DataFrame(clf.coef_, columns = df_dropped.columns[:-1])], ignore_index=True)     
    
    df_lr_coef_mean_abs = abs(df_lr_coef.mean().to_frame().T)
    
    #assign importance to per-residue
    hifP_impor_resids = []
    hif_impor_resids = []
    arnt_impor_resids = []
    
    for col in df_lr_coef_mean_abs.columns.values:   
        importance = df_lr_coef_mean_abs.at[0,col]    
        arnt_impor_resids.append([hif_1_pairs[col][0],importance])
        hifP_impor_resids.append([hifP_1_pairs[col][1],importance])
        hif_impor_resids.append([hif_1_pairs[col][1],importance])

    #use our previously written sum importance function
    lr_hif_impor_resids_sum = sum_elements(hif_impor_resids)
    lr_hifP_impor_resids_sum = sum_elements(hifP_impor_resids)
    lr_arnt_impor_resids_sum = sum_elements(arnt_impor_resids)
    
    #append to df
    LR_impo_res_hifP = pd.concat([LR_impo_res_hifP, (pd.DataFrame(np.reshape(lr_hifP_impor_resids_sum[:,1], (1,len(lr_hifP_impor_resids_sum))), columns = lr_hifP_impor_resids_sum[:,0]))])
    LR_impo_res_hif = pd.concat([LR_impo_res_hif, (pd.DataFrame(np.reshape(lr_hif_impor_resids_sum[:,1], (1,len(lr_hif_impor_resids_sum))), columns = lr_hif_impor_resids_sum[:,0]))])
    LR_impo_res_arnt = pd.concat([LR_impo_res_arnt, (pd.DataFrame(np.reshape(lr_arnt_impor_resids_sum[:,1], (1,len(lr_arnt_impor_resids_sum))), columns = lr_arnt_impor_resids_sum[:,0]))])


import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)
print("Training Random Forest ...")
#######RF part
for run in range(0,20):
    #correlation matrix shuffling and dropping

    #shuffle corr_matrix
    arr = np.arange(len(df_scaled.columns)-1)
    np.random.shuffle(arr)
    corr_matrix = corr_matrix_before.iloc[arr,arr]
    
    #select upper triangle of correlation matrix
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    
    #drop highly correlated features based on set threshold
    to_drop = [column for column in upper.columns if any(upper[column] > cutoff)]
    df_dropped = df_scaled.drop(columns = to_drop)
    

    #set up X and y the same as for the LR method 
    X = df_dropped.iloc[:,:-1]
    y = df_dropped['hif']
    num_features = X.shape[1]
    
    X, y = X.to_numpy(),y.to_numpy()
        
    #random_state 
    rndm_state=42
    
    X_train, X_test, y_train, y_test = train_test_split(X,y,test_size = 0.20, random_state = rndm_state) #same random_state as previous GS
    
    #create a dataframe to store test set performance
    f1,prec,recall,acc,ROC_AUC,conf = ([],[],[],[],[],[])
    y_train=y_train.astype('int')    
    #evaluate the performance of RF ,hyperparameters were tuned for an accuracy of 1
    model_name = 'RF'
    clf = eval(model_name)  
    clf.fit(X_train, y_train.ravel())
    df_rf_coef = pd.DataFrame(np.reshape(clf.feature_importances_, (1,num_features)), columns = df_dropped.columns[:-1])
           
    #assign importance to per-residue
    hifP_impor_resids = []
    hif_impor_resids = []
    arnt_impor_resids = []
    
    
    for col in df_rf_coef.columns.values:
        
        importance = df_rf_coef.at[0,col]
        
        arnt_impor_resids.append([hif_1_pairs[col][0],importance])
        hif_impor_resids.append([hif_1_pairs[col][1],importance])
        hifP_impor_resids.append([hifP_1_pairs[col][1],importance])

    #use our previous sum importance function to quantify residue importance
    rf_hif_impor_resids_sum = sum_elements(hif_impor_resids)
    rf_hifP_impor_resids_sum = sum_elements(hifP_impor_resids)
    rf_arnt_impor_resids_sum = sum_elements(arnt_impor_resids)
   
    #append to df in the same way as we did for the LR method -- make sure to change the names of arrays from containing 'LR' to 'RF' identifiers
    RF_impo_res_hif = pd.concat([RF_impo_res_hif,(pd.DataFrame(np.reshape(rf_hif_impor_resids_sum[:,1], (1,len(rf_hif_impor_resids_sum))), columns = rf_hif_impor_resids_sum[:,0]))])
    RF_impo_res_hifP = pd.concat([RF_impo_res_hifP, (pd.DataFrame(np.reshape(rf_hifP_impor_resids_sum[:,1], (1,len(rf_hifP_impor_resids_sum))), columns = rf_hifP_impor_resids_sum[:,0]))])
    RF_impo_res_arnt = pd.concat([RF_impo_res_arnt, (pd.DataFrame(np.reshape(rf_arnt_impor_resids_sum[:,1], (1,len(rf_arnt_impor_resids_sum))), columns = rf_arnt_impor_resids_sum[:,0]))])


cut_th = 0.9

print("Training MLP ...")
#run 20 times
for run in range(0,20):
    #shuffle corr_matrix
    arr = np.arange(len(df_scaled.columns)-1)
    np.random.shuffle(arr)
    corr_matrix = corr_matrix_before.iloc[arr,arr]

    #keeping the upper (right) triangular matrix without the main diagonal
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    
    #removed a column (i.e., feature), if any element(s) in the column of the upper triangular matrix is/are 
    #larger than the threshold value
    to_drop = [column for column in upper.columns if any(upper[column] > cut_th)]
    df_dropped = df_scaled.drop(columns = to_drop)
    X = df_dropped.iloc[:,:-1]
    y = df_dropped['hif']
    
    if type(X) is not np.ndarray:
        X, y = X.to_numpy(),y.to_numpy()
    else:
        print('X,y already converted to ndarray')
        
    #convert labels to one hot code for MLP
    one_hot_y = y[:,None]==np.array([1,2])
    X_train, X_test, y_train, y_test = train_test_split(X,one_hot_y,test_size = 0.20, random_state = 666) 
    
    clf=MLP.fit(X_train, y_train)
        
    ####Layer-Wise Relevance Propagation    
    #Feature importance was extracted from MLP using Layer-Wise Relevance Propagation (LRP)
    W = clf.coefs_
    B = clf.intercepts_
    L = len(W)   
    A = [X]+[None]*L
    for l in range(L):
        A[l+1] = np.maximum(0,A[l].dot(W[l])+B[l])
        
    R = [None]*L + [A[L]*one_hot_y]
    
    #LRP propagates relevance R from the output layer to the input layer thought the weights of the network and
    #neural activations. The propagation follows the LPR-0 rule
    for l in range(0,L)[::-1]:    
        w = W[l]
        b = B[l]     
        z = A[l].dot(w)+b
        s = R[l+1] / z               
        c = s.dot(w.T)               
        R[l] = A[l]*c       
    
    #get each feature importance
    df_mlp_coef = pd.DataFrame(np.reshape(R[0].mean(axis=0), (1,X.shape[1])), columns = df_dropped.columns[:-1])
    
    #assign importance from features to each residue with sum_elements method 
    hif_impor_resids = []
    hifP_impor_resids = []
    arnt_impor_resids = []
    respairs_impor = []
    
    for col in df_mlp_coef.columns.values:
        importance = df_mlp_coef.at[0,col]
        
        respairs_impor.append([hif_1_pairs[col],importance])
        arnt_impor_resids.append([hif_1_pairs[col][0],importance])
        hifP_impor_resids.append([hifP_1_pairs[col][1],importance])
        hif_impor_resids.append([hif_1_pairs[col][1],importance])

    #use our sum elements function to determine residue importance   
    mlp_hif_impor_resids_sum = sum_elements(hif_impor_resids)
    mlp_hifP_impor_resids_sum = sum_elements(hifP_impor_resids)
    mlp_arnt_impor_resids_sum = sum_elements(arnt_impor_resids)
    # print(respairs_impor)
    # mlp_respairs_impor_sum = sum_elements_respairs(respairs_impor)



    #append dataframes with residue importances
    mlp_impo_res_hif = pd.concat([mlp_impo_res_hif,(pd.DataFrame(np.reshape(mlp_hif_impor_resids_sum[:,1], (1,len(mlp_hif_impor_resids_sum))), columns = mlp_hif_impor_resids_sum[:,0]))])
    mlp_impo_res_hifP = pd.concat([mlp_impo_res_hifP, (pd.DataFrame(np.reshape(mlp_hifP_impor_resids_sum[:,1], (1,len(mlp_hifP_impor_resids_sum))), columns = mlp_hifP_impor_resids_sum[:,0]))])
    mlp_impo_res_arnt = pd.concat([mlp_impo_res_arnt, (pd.DataFrame(np.reshape(mlp_arnt_impor_resids_sum[:,1], (1,len(mlp_arnt_impor_resids_sum))), columns = mlp_arnt_impor_resids_sum[:,0]))])
#     mlp_respairs_impor = mlp_respairs_impor.append(pd.DataFrame(np.reshape(mlp_respairs_impor_sum[:,1], (1,len(mlp_respairs_impor_sum))), columns = mlp_respairs_impor_sum[:,0]))




RF_impo_res_hif = RF_impo_res_hif.fillna(0)
LR_impo_res_hif = LR_impo_res_hif.fillna(0)
mlp_impo_res_hif = mlp_impo_res_hif.fillna(0)

RF_impo_res_hifP = RF_impo_res_hifP.fillna(0)
LR_impo_res_hifP = LR_impo_res_hifP.fillna(0) 
mlp_impo_res_hifP = mlp_impo_res_hifP.fillna(0)

RF_impo_res_arnt = RF_impo_res_arnt.fillna(0)
LR_impo_res_arnt = LR_impo_res_arnt.fillna(0)
mlp_impo_res_arnt= mlp_impo_res_arnt.fillna(0)

print("Writing results ... ")
df_LR = pd.DataFrame(LR_impo_res_hif.mean())
df_LR.to_csv("i{}_LR_hif.csv".format(interface), index=True, header=None)
df_RF = pd.DataFrame(RF_impo_res_hif.mean())
df_RF.to_csv("i{}_RF_hif.csv".format(interface), index=True, header=None)
df_MLP = pd.DataFrame(mlp_impo_res_hif.mean())
df_MLP.to_csv("i{}_MLP_hif.csv".format(interface), index=True, header=None)

df_LR_arnt = pd.DataFrame(LR_impo_res_arnt.mean())
df_LR_arnt.to_csv("i{}_LR_arnt.csv".format(interface), index=True, header=None)
df_RF_arnt = pd.DataFrame(RF_impo_res_arnt.mean())
df_RF_arnt.to_csv("i{}_RF__arnt.csv".format(interface), index=True, header=None)
df_MLP_arnt = pd.DataFrame(mlp_impo_res_arnt.mean())
df_MLP_arnt.to_csv("i{}_MLP_arnt.csv".format(interface), index=True, header=None)
print("Done!")
