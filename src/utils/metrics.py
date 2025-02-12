import numpy as np
from sklearn import linear_model
from scipy.stats import pearsonr, spearmanr
from lifelines.utils import concordance_index
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, roc_auc_score, precision_recall_curve, auc

def get_rm2(ys_orig, ys_line):
    r2 = r_squared_error(ys_orig, ys_line)
    r02 = squared_error_zero(ys_orig, ys_line)

    return r2 * (1 - np.sqrt(np.absolute((r2 * r2) - (r02 * r02))))

def squared_error_zero(y_obs, y_pred):
    k = get_k(y_obs, y_pred)

    y_obs = np.array(y_obs)
    y_pred = np.array(y_pred)
    y_obs_mean = [np.mean(y_obs) for y in y_obs]
    upp = sum((y_obs - (k * y_pred)) * (y_obs - (k * y_pred)))
    down = sum((y_obs - y_obs_mean) * (y_obs - y_obs_mean))

    return 1 - (upp / float(down))

def get_k(y_obs, y_pred):
    y_obs = np.array(y_obs)
    y_pred = np.array(y_pred)

    return sum(y_obs * y_pred) / float(sum(y_pred * y_pred))

def r_squared_error(y_obs, y_pred):
    y_obs = np.array(y_obs)
    y_pred = np.array(y_pred)
    y_obs_mean = [np.mean(y_obs) for y in y_obs]
    y_pred_mean = [np.mean(y_pred) for y in y_pred]

    mult = sum((y_pred - y_pred_mean) * (y_obs - y_obs_mean))
    mult = mult * mult

    y_obs_sq = sum((y_obs - y_obs_mean) * (y_obs - y_obs_mean))
    y_pred_sq = sum((y_pred - y_pred_mean) * (y_pred - y_pred_mean))

    return mult / float(y_obs_sq * y_pred_sq)

def get_results(labels, predictions):
    
    labels = np.array(labels).reshape(-1)
    predictions = np.array(predictions).reshape(-1)
    MSE = mean_squared_error(labels, predictions)
    RMSE = mean_squared_error(labels, predictions)**0.5
    MAE = mean_absolute_error(labels, predictions)
    PCC = pearsonr(labels, predictions)
    CI = concordance_index(labels, predictions)
    r2 = r2_score(labels, predictions)
    SPEARMAN = spearmanr(labels, predictions)
    
    regr = linear_model.LinearRegression()
    regr.fit(predictions.reshape(-1, 1), labels.reshape(-1, 1))
    testpredy = regr.predict(predictions.reshape(-1, 1))
    #testmse = mean_squared_error(labels.flatten(), testpredy.flatten())
    testmse = mean_squared_error(labels, testpredy.flatten())
    num = labels.shape[0]
    SD = np.sqrt((testmse * num) / (num -1))
    
    rm2 = get_rm2(labels, predictions)
    
    return MSE, MAE, RMSE, PCC[0], SPEARMAN[0], CI, r2, SD, rm2  # 소숫점 4번