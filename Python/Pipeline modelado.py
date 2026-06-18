# -*- coding: utf-8 -*-
"""
Created on Thu May  28 20:34:23 2026

@author: alfon
"""

import pandas as pd, numpy as np, json, warnings
warnings.filterwarnings("ignore")
from sklearn.model_selection import train_test_split, cross_val_score, KFold, RandomizedSearchCV
from sklearn.linear_model import RidgeCV, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.inspection import permutation_importance
import xgboost as xgb

RNG = 42
np.random.seed(RNG)

# ---------- LOAD ----------
lin = pd.read_csv('C:/Users/alfon/OneDrive/Escritorio/CUARTO DE CARRERA/TFG/dataset_for_linear.csv')
lin = lin.rename(columns={lin.columns[-1]: lin.columns[-1].rstrip(';')})
lin['lang_other'] = lin['lang_other'].astype(str).str.rstrip(';').astype(int)
trees = pd.read_csv('C:/Users/alfon/OneDrive/Escritorio/CUARTO DE CARRERA/TFG/dataset_for_trees.csv')

assert (lin['tconst'].values == trees['tconst'].values).all()
y = lin['averageRating'].values
N = len(y)

# ---------- COMMON SPLIT (same rows for both datasets) ----------
# stratify on rating bins so train/test have comparable target distributions
ybin = pd.qcut(y, q=10, labels=False, duplicates='drop')
idx = np.arange(N)
tr_idx, te_idx = train_test_split(idx, test_size=0.20, random_state=RNG, stratify=ybin)
print(f"N={N}  train={len(tr_idx)}  test={len(te_idx)}")

# ---------- FEATURE SETS ----------
# Linear: use the curated scaled/encoded columns as designed
lin_feats = [c for c in lin.columns if c not in ('tconst','title','averageRating')]
Xlin = lin[lin_feats].values

# Trees: pick ONE version per concept (trees are invariant to monotonic transforms),
# drop redundant clipped/rank/qbin variants and redundant age/year variants.
drop_trees = {'tconst','title','averageRating','startYear','edad_eff',
              'numVotes_p95','rank_numVotes','numVotes_qbin',
              'popularity_p95','rank_popularity','popularity_qbin',
              'rank_votes_per_year','votes_per_year_qbin'}
tree_feats = [c for c in trees.columns if c not in drop_trees]
# impute the 2 runtime nulls with TRAIN median (no leakage)
tr_runtime_median = np.nanmedian(trees['runtimeMinutes'].values[tr_idx])
trees_imp = trees.copy()
trees_imp['runtimeMinutes'] = trees_imp['runtimeMinutes'].fillna(tr_runtime_median)
Xtree = trees_imp[tree_feats].values
print(f"linear features: {len(lin_feats)} | tree features: {len(tree_feats)}")

# exposure (post-release) variables -> for the pre-release sensitivity model
exposure = {'numVotes','popularity','votes_per_year_p95'}
prerel_feats = [c for c in tree_feats if c not in exposure]

ytr, yte = y[tr_idx], y[te_idx]

def metrics(ytrue, ypred):
    return dict(MAE=float(mean_absolute_error(ytrue,ypred)),
                RMSE=float(np.sqrt(mean_squared_error(ytrue,ypred))),
                R2=float(r2_score(ytrue,ypred)))

def cv_metrics(model, X, ytr_, k=5):
    kf = KFold(n_splits=k, shuffle=True, random_state=RNG)
    mae = -cross_val_score(model, X, ytr_, cv=kf, scoring='neg_mean_absolute_error')
    rmse = -cross_val_score(model, X, ytr_, cv=kf, scoring='neg_root_mean_squared_error')
    r2 = cross_val_score(model, X, ytr_, cv=kf, scoring='r2')
    return dict(MAE=(float(mae.mean()),float(mae.std())),
                RMSE=(float(rmse.mean()),float(rmse.std())),
                R2=(float(r2.mean()),float(r2.std())),
                folds_R2=[float(v) for v in r2], folds_MAE=[float(v) for v in mae])

def bootstrap_ci(ytrue, ypred, B=1500):
    ytrue=np.asarray(ytrue); ypred=np.asarray(ypred); n=len(ytrue)
    rng=np.random.default_rng(RNG)
    M=[];R=[];Q=[]
    for _ in range(B):
        s=rng.integers(0,n,n)
        M.append(mean_absolute_error(ytrue[s],ypred[s]))
        R.append(np.sqrt(mean_squared_error(ytrue[s],ypred[s])))
        Q.append(r2_score(ytrue[s],ypred[s]))
    ci=lambda a:[float(np.percentile(a,2.5)),float(np.percentile(a,97.5))]
    return dict(MAE_CI=ci(M),RMSE_CI=ci(R),R2_CI=ci(Q))

results={'meta':{'N':N,'n_train':len(tr_idx),'n_test':len(te_idx),
                 'target_mean':float(y.mean()),'target_std':float(y.std()),
                 'n_lin_feats':len(lin_feats),'n_tree_feats':len(tree_feats)}}

# ================= 0. BASELINE (Dummy = mean) =================
dum=DummyRegressor(strategy='mean').fit(Xtree[tr_idx],ytr)
results['baseline']={'test':metrics(yte,dum.predict(Xtree[te_idx]))}
print("baseline done")

# ================= 1. RIDGE (linear dataset) =================
alphas=np.logspace(-3,3,25)
ridge_cv=RidgeCV(alphas=alphas,cv=5).fit(Xlin[tr_idx],ytr)
best_alpha=float(ridge_cv.alpha_)
ridge=Ridge(alpha=best_alpha,random_state=RNG)
ridge.fit(Xlin[tr_idx],ytr)
ridge_pred_te=ridge.predict(Xlin[te_idx])
ridge_pred_tr=ridge.predict(Xlin[tr_idx])
results['ridge']={'best_alpha':best_alpha,
    'train':metrics(ytr,ridge_pred_tr),
    'cv':cv_metrics(Ridge(alpha=best_alpha),Xlin[tr_idx],ytr),
    'test':metrics(yte,ridge_pred_te),
    'test_ci':bootstrap_ci(yte,ridge_pred_te),
    'coefs':sorted([(lin_feats[i],float(ridge.coef_[i])) for i in range(len(lin_feats))],
                    key=lambda t:-abs(t[1]))}
print("ridge done alpha=",best_alpha)

# ================= 2. RANDOM FOREST (trees dataset, intermediate) =================
rf=RandomForestRegressor(n_estimators=400,max_depth=None,min_samples_leaf=5,
                         n_jobs=-1,random_state=RNG)
rf.fit(Xtree[tr_idx],ytr)
rf_pred_te=rf.predict(Xtree[te_idx])
results['rf']={'train':metrics(ytr,rf.predict(Xtree[tr_idx])),
    'cv':cv_metrics(RandomForestRegressor(n_estimators=150,min_samples_leaf=5,n_jobs=-1,random_state=RNG),Xtree[tr_idx],ytr,k=3),
    'test':metrics(yte,rf_pred_te),
    'test_ci':bootstrap_ci(yte,rf_pred_te)}
print("rf done")

# ================= 3. XGBOOST (trees dataset) with tuning + early stopping =================
# inner validation split for early stopping
tr2,val = train_test_split(np.arange(len(tr_idx)),test_size=0.15,random_state=RNG)
Xtr_x=Xtree[tr_idx]; 
param_dist={'n_estimators':[300,500,800,1200],
            'max_depth':[3,4,5,6,8],
            'learning_rate':[0.01,0.02,0.05,0.1],
            'subsample':[0.7,0.8,1.0],
            'colsample_bytree':[0.6,0.8,1.0],
            'min_child_weight':[1,3,5,10],
            'reg_lambda':[0.5,1,2,5],
            'reg_alpha':[0,0.5,1]}
base_xgb=xgb.XGBRegressor(objective='reg:squarederror',tree_method='hist',
                          random_state=RNG,n_jobs=-1)
search=RandomizedSearchCV(base_xgb,param_dist,n_iter=25,
        scoring="neg_mean_absolute_error",cv=3,random_state=RNG,n_jobs=-1,verbose=0)
search.fit(Xtr_x,ytr)
best_params=search.best_params_
print("xgb best params:",best_params)

# refit best with early stopping on validation
xgb_final=xgb.XGBRegressor(objective='reg:squarederror',tree_method='hist',
                           random_state=RNG,n_jobs=-1,early_stopping_rounds=50,
                           **best_params)
xgb_final.fit(Xtr_x[tr2],ytr[tr2],eval_set=[(Xtr_x[val],ytr[val])],verbose=False)
best_iter=int(xgb_final.best_iteration)
xgb_pred_te=xgb_final.predict(Xtree[te_idx])
xgb_pred_tr=xgb_final.predict(Xtr_x)
# clean CV estimator (best params, fixed n_estimators=best_iter, no early stop)
cv_xgb=xgb.XGBRegressor(objective='reg:squarederror',tree_method='hist',random_state=RNG,
        n_jobs=-1,**{**best_params,'n_estimators':max(best_iter,50)})
results['xgb']={'best_params':{k:(int(v) if isinstance(v,(np.integer,)) else v) for k,v in best_params.items()},
    'best_iteration':best_iter,
    'train':metrics(ytr,xgb_pred_tr),
    'cv':cv_metrics(cv_xgb,Xtr_x,ytr),
    'test':metrics(yte,xgb_pred_te),
    'test_ci':bootstrap_ci(yte,xgb_pred_te)}
# importances (gain)
booster_imp=xgb_final.get_booster().get_score(importance_type='gain')
gain={tree_feats[int(k[1:])]:float(v) for k,v in booster_imp.items()}
gain_sorted=sorted(gain.items(),key=lambda t:-t[1])
results['xgb']['gain_importance']=gain_sorted
# permutation importance on test (more reliable)
perm=permutation_importance(xgb_final,Xtree[te_idx],yte,n_repeats=10,random_state=RNG,n_jobs=-1,scoring='neg_mean_absolute_error')
perm_sorted=sorted([(tree_feats[i],float(perm.importances_mean[i]),float(perm.importances_std[i]))
                    for i in range(len(tree_feats))],key=lambda t:-t[1])
results['xgb']['perm_importance']=perm_sorted
print("xgb done best_iter=",best_iter)

# ================= 4. PRE-RELEASE SENSITIVITY MODEL (no exposure vars) =================
Xpre=trees_imp[prerel_feats].values
xgb_pre=xgb.XGBRegressor(objective='reg:squarederror',tree_method='hist',random_state=RNG,
        n_jobs=-1,**{**best_params,'n_estimators':max(best_iter,50)})
xgb_pre.fit(Xpre[tr_idx],ytr)
pre_pred=xgb_pre.predict(Xpre[te_idx])
results['xgb_prerelease']={'features':prerel_feats,'test':metrics(yte,pre_pred),
    'test_ci':bootstrap_ci(yte,pre_pred)}
print("prerelease done")

# save arrays needed for plots
np.savez('C:/Users/alfon/OneDrive/Escritorio/CUARTO DE CARRERA/TFG',
    yte=yte, ytr=ytr,
    ridge_pred_te=ridge_pred_te, ridge_pred_tr=ridge_pred_tr,
    xgb_pred_te=xgb_pred_te, xgb_pred_tr=xgb_pred_tr,
    rf_pred_te=rf_pred_te, pre_pred=pre_pred, y_all=y)

with open('C:/Users/alfon/OneDrive/Escritorio/CUARTO DE CARRERA/TFG/results.json','w') as f:
    json.dump(results,f,indent=2)
print("\nSAVED results.json")
