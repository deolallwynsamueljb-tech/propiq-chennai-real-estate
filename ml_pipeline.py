"""
╔══════════════════════════════════════════════════════════════════════╗
║  PROPIQ CHENNAI — ENTERPRISE ML PIPELINE v2.0                       ║
║  Afynix Digital Internship · Week 1 · Regression                    ║
║  Author  : Helen Soffia · CIT · ECE · Reg: 712721104034             ║
╚══════════════════════════════════════════════════════════════════════╝
"""

import pandas as pd, numpy as np, os, sys, warnings, logging, time
from datetime import datetime
from typing import Optional, Tuple, Dict, List, Union

from sklearn.model_selection import train_test_split, cross_val_score, KFold, GridSearchCV
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler, RobustScaler
from sklearn.metrics import (r2_score, mean_squared_error, mean_absolute_error,
                              mean_absolute_percentage_error, explained_variance_score)
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.pipeline import Pipeline
import warnings; warnings.filterwarnings('ignore')

logging.basicConfig(level=logging.INFO, format='%(asctime)s  %(levelname)-8s  %(message)s', datefmt='%H:%M:%S')
logger = logging.getLogger('PropIQ')

VERSION      = '2.0.0'
RANDOM_STATE = 42
TEST_SIZE    = 0.20
CV_FOLDS     = 5
PRICE_FLOOR  = 3_000_000
PRICE_CEIL   = 50_000_000

LOCATION_TIERS = {
    'Adyar':'Premium','Anna Nagar':'Premium','T Nagar':'Premium',
    'Velachery':'Mid-Range','Sholinganallur':'Growing',
    'Porur':'Mid-Range','Chromepet':'Affordable','Ambattur':'Affordable',
}

BASE_FEATURES = ['area_sqft','bedrooms','bathrooms','floor','age_years',
                 'parking','gym','swimming_pool','location_enc','furnishing_enc']
ENG_FEATURES  = ['room_ratio','total_rooms','amenity_score','luxury_score',
                 'is_new','age_log','floor_ratio','is_ground_floor',
                 'area_per_room','area_sqft_sq','bedroom_area',
                 'is_premium_location','size_per_bedroom']

def fmt_price(v):
    l=v/1e5
    return f'₹{l/100:.2f}Cr' if l>=100 else f'₹{l:.1f}L'

def clip_price(v):
    return float(np.clip(v, PRICE_FLOOR, PRICE_CEIL))

def get_price_band(p):
    l=p/1e5
    if l<50: return 'Budget'
    if l<100: return 'Affordable'
    if l<200: return 'Mid-Range'
    if l<350: return 'Premium'
    return 'Luxury'

def load_and_inspect(df):
    missing     = df.isnull().sum().to_dict()
    missing_pct = (df.isnull().mean()*100).round(2).to_dict()
    price_stats = {}
    if 'price' in df.columns:
        p=df['price'].dropna()
        price_stats={'min':float(p.min()),'max':float(p.max()),'mean':float(p.mean()),
                     'median':float(p.median()),'std':float(p.std()),
                     'min_L':fmt_price(p.min()),'max_L':fmt_price(p.max()),
                     'mean_L':fmt_price(p.mean()),'median_L':fmt_price(p.median())}
    total_cells=df.shape[0]*df.shape[1]
    miss_cells =df.isnull().sum().sum()
    completeness=1-(miss_cells/total_cells)
    dup_rows=df.duplicated().sum()
    uniqueness=1-(dup_rows/df.shape[0])
    dq=round((completeness*0.7+uniqueness*0.3)*100,1)
    return {'shape':df.shape,'columns':list(df.columns),
            'dtypes':df.dtypes.astype(str).to_dict(),
            'missing':missing,'missing_pct':missing_pct,
            'describe':df.describe().round(2),'sample':df.head(10),
            'memory_mb':round(df.memory_usage(deep=True).sum()/1024**2,3),
            'price_stats':price_stats,'data_quality_score':dq,
            'duplicate_rows':int(dup_rows),'total_missing_cells':int(miss_cells)}

def detect_outliers(df, column, method='iqr'):
    if column not in df.columns: return {'error':f'Column {column} not found'}
    data=df[column].dropna()
    if method=='iqr':
        q1,q3=data.quantile(0.25),data.quantile(0.75)
        iqr=q3-q1; lower=q1-1.5*iqr; upper=q3+1.5*iqr
        outliers=data[(data<lower)|(data>upper)]
    else:
        z=np.abs((data-data.mean())/data.std()); outliers=data[z>3]
        lower=data.mean()-3*data.std(); upper=data.mean()+3*data.std()
    pct=(len(outliers)/len(data))*100
    return {'column':column,'count':int(len(outliers)),'percentage':round(pct,2),
            'lower_bound':round(float(lower),2),'upper_bound':round(float(upper),2),
            'recommendation':'Remove outliers' if pct>5 else 'Acceptable'}

def clean_data(df, strategy='median', remove_outliers=False, outlier_std=3.5):
    df=df.copy()
    LOC_MAP={'chrompet':'Chromepet','chromepet':'Chromepet','anna nagar':'Anna Nagar',
             't nagar':'T Nagar','adyar':'Adyar','velachery':'Velachery',
             'porur':'Porur','ambattur':'Ambattur','sholinganallur':'Sholinganallur'}
    FURN_MAP={'semi furnished':'Semi-Furnished','semi-furnished':'Semi-Furnished',
              'furnished':'Furnished','unfurnished':'Unfurnished'}
    if 'location' in df.columns:
        df['location']=(df['location'].astype(str).str.strip().str.lower()
                        .map(lambda x: LOC_MAP.get(x, x.title())))
    if 'furnishing' in df.columns:
        df['furnishing']=(df['furnishing'].astype(str).str.strip().str.lower()
                          .map(lambda x: FURN_MAP.get(x, x.title())))
    num_cols=['area_sqft','age_years','floor','bedrooms','bathrooms','parking']
    for col in num_cols:
        if col in df.columns and df[col].isnull().any():
            fv=df[col].median() if strategy=='median' else (df[col].mean() if strategy=='mean' else 0)
            df[col]=df[col].fillna(fv)
    for col in ['location','furnishing']:
        if col in df.columns and df[col].isnull().any():
            df[col]=df[col].fillna(df[col].mode()[0])
    df=df.drop_duplicates()
    if remove_outliers and 'price' in df.columns:
        mu=df['price'].mean(); sig=df['price'].std(); thr=mu+outlier_std*sig
        df=df[df['price']<=thr]
    for col in ['area_sqft','bedrooms','bathrooms','floor','age_years','parking']:
        if col in df.columns: df[col]=df[col].clip(lower=0)
    if 'bedrooms'  in df.columns: df['bedrooms'] =df['bedrooms'].clip(1,8)
    if 'bathrooms' in df.columns: df['bathrooms']=df['bathrooms'].clip(1,8)
    return df.reset_index(drop=True)

def validate_input(inp):
    errors=[]
    for k in ['location','area_sqft','bedrooms','bathrooms','furnishing']:
        if k not in inp: errors.append(f'Missing: {k}')
    if 'area_sqft' in inp and not (200<=inp['area_sqft']<=10000): errors.append('area_sqft out of range')
    if 'bedrooms'  in inp and not (1<=inp['bedrooms']<=8):        errors.append('bedrooms out of range')
    if 'location'  in inp and inp['location'] not in LOCATION_TIERS: errors.append(f"Unknown location: {inp['location']}")
    return len(errors)==0, errors

def get_correlation(df, target='price'):
    num=df.select_dtypes(include=np.number)
    if target not in num.columns: return pd.Series(dtype=float)
    corr=num.corr()[target].drop(target)
    return corr.reindex(corr.abs().sort_values(ascending=False).index).round(3)

def get_location_stats(df):
    if 'location' not in df.columns or 'price' not in df.columns: return pd.DataFrame()
    agg=df.groupby('location').agg(count=('price','count'),avg_price=('price','mean'),
        median_price=('price','median'),min_price=('price','min'),
        max_price=('price','max'),std_price=('price','std'),
        avg_area=('area_sqft','mean')).round(0)
    agg['avg_price_L']   =(agg['avg_price']/1e5).round(1).astype(str)+'L'
    agg['median_price_L']=(agg['median_price']/1e5).round(1).astype(str)+'L'
    agg['tier']=agg.index.map(lambda x: LOCATION_TIERS.get(x,'Unknown'))
    return agg.sort_values('avg_price',ascending=False)

def price_segment_analysis(df):
    bins=[0,5e6,1e7,2e7,3.5e7,1e9]; labels=['Budget','Affordable','Mid-Range','Premium','Luxury']
    df=df.copy(); df['segment']=pd.cut(df['price'],bins=bins,labels=labels)
    agg=df.groupby('segment',observed=True).agg(count=('price','count'),avg_price=('price','mean'),
        avg_area=('area_sqft','mean'),avg_beds=('bedrooms','mean')).round(1)
    agg['avg_price_L']=(agg['avg_price']/1e5).round(1).astype(str)+'L'
    agg['share_pct']=(agg['count']/agg['count'].sum()*100).round(1)
    return agg

def furnishing_analysis(df):
    if 'furnishing' not in df.columns: return pd.DataFrame()
    agg=df.groupby('furnishing').agg(count=('price','count'),avg_price=('price','mean'),
        avg_area=('area_sqft','mean')).round(0)
    agg['avg_price_L']=(agg['avg_price']/1e5).round(1).astype(str)+'L'
    return agg.sort_values('avg_price',ascending=False)

def bedroom_analysis(df):
    if 'bedrooms' not in df.columns: return pd.DataFrame()
    agg=df.groupby('bedrooms').agg(count=('price','count'),avg_price=('price','mean'),
        min_price=('price','min'),max_price=('price','max')).round(0)
    agg['avg_price_L']=(agg['avg_price']/1e5).round(1).astype(str)+'L'
    return agg

def feature_engineering(df):
    df=df.copy()
    le_loc=LabelEncoder(); le_furn=LabelEncoder()
    if 'location'  in df.columns: df['location_enc']  =le_loc.fit_transform(df['location'].astype(str))
    if 'furnishing' in df.columns: df['furnishing_enc']=le_furn.fit_transform(df['furnishing'].astype(str))
    if 'bedrooms' in df.columns and 'bathrooms' in df.columns:
        df['room_ratio'] =df['bathrooms']/df['bedrooms'].replace(0,1)
        df['total_rooms']=df['bedrooms']+df['bathrooms']
    if all(c in df.columns for c in ['gym','swimming_pool','parking']):
        df['amenity_score']=df['gym']+df['swimming_pool']+df['parking']
        df['luxury_score'] =df['gym']*1.5+df['swimming_pool']*2.0+df['parking']*1.0
    if 'age_years' in df.columns:
        df['is_new'] =(df['age_years']<5).astype(int)
        df['age_log']=np.log1p(df['age_years'])
    if 'floor' in df.columns:
        df['floor_ratio']    =df['floor']/20.0
        df['is_ground_floor']=(df['floor']==0).astype(int)
    if 'area_sqft' in df.columns:
        df['area_sqft_sq']=df['area_sqft']**2/1e6
        if 'total_rooms' in df.columns:
            df['area_per_room']=df['area_sqft']/df['total_rooms'].replace(0,1)
        if 'bedrooms' in df.columns:
            df['bedroom_area']    =df['bedrooms']*df['area_sqft']/1000
            df['size_per_bedroom']=df['area_sqft']/df['bedrooms'].replace(0,1)
    if 'location' in df.columns:
        df['is_premium_location']=df['location'].map(lambda x:1 if LOCATION_TIERS.get(x,'')=='Premium' else 0)
    return df, le_loc, le_furn

def get_feature_columns(df_eng):
    all_f=BASE_FEATURES+ENG_FEATURES
    return [f for f in all_f if f in df_eng.columns]

def _metrics(y_true, y_pred, label=''):
    r2  =r2_score(y_true,y_pred)
    rmse=np.sqrt(mean_squared_error(y_true,y_pred))
    mae =mean_absolute_error(y_true,y_pred)
    mape=mean_absolute_percentage_error(y_true,y_pred)*100
    evs =explained_variance_score(y_true,y_pred)
    if label: logger.info(f'  {label:20s}  R²={r2:.4f}  RMSE={fmt_price(rmse)}  MAPE={mape:.1f}%')
    return {'R²':round(r2,4),'RMSE':round(rmse,0),'MAE':round(mae,0),
            'MAPE':round(mape,2),'EVS':round(evs,4),
            'RMSE_L':fmt_price(rmse),'MAE_L':fmt_price(mae)}

def train_models(df):
    df=df.dropna().copy()
    feat_cols=get_feature_columns(df)
    X_raw=df[feat_cols].values; y=df['price'].values
    scaler=StandardScaler(); X_sc=scaler.fit_transform(X_raw)
    X_tr,X_te,y_tr,y_te=train_test_split(X_sc,y,test_size=TEST_SIZE,random_state=RANDOM_STATE)
    logger.info(f'Train:{len(X_tr)}  Test:{len(X_te)}  Features:{len(feat_cols)}')

    models_def={
        'lr': LinearRegression(),
        'rf': RandomForestRegressor(n_estimators=200,max_depth=12,
              min_samples_leaf=2,min_samples_split=5,random_state=RANDOM_STATE,n_jobs=-1),
        'gb': GradientBoostingRegressor(n_estimators=150,max_depth=6,
              learning_rate=0.05,subsample=0.85,random_state=RANDOM_STATE),
    }
    trained={}; tr_m={}; te_m={}; te_p={}
    for name,mdl in models_def.items():
        mdl.fit(X_tr,y_tr)
        tr_p=mdl.predict(X_tr); te_pred=mdl.predict(X_te)
        trained[name]=mdl
        tr_m[name]=_metrics(y_tr,tr_p,f'{name.upper()} train')
        te_m[name]=_metrics(y_te,te_pred,f'{name.upper()} test ')
        te_p[name]=te_pred

    cv_lr=cross_val_score(trained['lr'],X_sc,y,cv=CV_FOLDS,scoring='r2',n_jobs=-1)
    cv_rf=cross_val_score(trained['rf'],X_sc,y,cv=CV_FOLDS,scoring='r2',n_jobs=-1)
    fi=pd.Series(trained['rf'].feature_importances_,index=feat_cols).sort_values(ascending=False).round(4)

    logger.info(f'\nSample preds (RF): {[fmt_price(v) for v in te_p["rf"][:5]]}')

    return {
        'feature_cols':feat_cols,'X_train':X_tr,'X_test':X_te,'y_train':y_tr,'y_test':y_te,
        'scaler':scaler,'lr_model':trained['lr'],'rf_model':trained['rf'],'gb_model':trained['gb'],
        'lr_train_metrics':tr_m['lr'],'rf_train_metrics':tr_m['rf'],'gb_train_metrics':tr_m['gb'],
        'lr_test_metrics':te_m['lr'],'rf_test_metrics':te_m['rf'],'gb_test_metrics':te_m['gb'],
        'lr_test_pred':te_p['lr'],'rf_test_pred':te_p['rf'],'gb_test_pred':te_p['gb'],
        'cv_lr_mean':round(float(cv_lr.mean()),4),'cv_lr_std':round(float(cv_lr.std()),4),
        'cv_rf_mean':round(float(cv_rf.mean()),4),'cv_rf_std':round(float(cv_rf.std()),4),
        'feature_importances':fi,
    }

def overfitting_report(results):
    report={}
    for name in ['lr','rf','gb']:
        tr=results.get(f'{name}_train_metrics',{}); te=results.get(f'{name}_test_metrics',{})
        if not tr or not te: continue
        gap=round(tr['R²']-te['R²'],4)
        v='Healthy' if gap<0.05 else ('Slight overfit' if gap<0.10 else ('Moderate overfit' if gap<0.20 else 'Severe overfit'))
        a='No action' if gap<0.05 else ('Minor regularisation' if gap<0.10 else 'Reduce max_depth')
        report[name.upper()]={'train_r2':tr['R²'],'test_r2':te['R²'],'gap':gap,'verdict':v,'action':a}
    return report

def predict_price(model, scaler, le_loc, le_furn, feature_cols, inp):
    row={}
    row['area_sqft']    =float(inp.get('area_sqft',1000))
    row['bedrooms']     =int(inp.get('bedrooms',2))
    row['bathrooms']    =int(inp.get('bathrooms',2))
    row['floor']        =float(inp.get('floor',5))
    row['age_years']    =float(inp.get('age_years',5))
    row['parking']      =int(inp.get('parking',1))
    row['gym']          =int(inp.get('gym',0))
    row['swimming_pool']=int(inp.get('swimming_pool',0))
    try: row['location_enc']  =int(le_loc.transform([inp['location']])[0])
    except: row['location_enc']=0
    try: row['furnishing_enc']=int(le_furn.transform([inp['furnishing']])[0])
    except: row['furnishing_enc']=1

    beds=max(row['bedrooms'],1); baths=row['bathrooms']
    area=row['area_sqft']; age=row['age_years']; flr=row['floor']
    gym_v=row['gym']; pool=row['swimming_pool']; park=row['parking']

    row['room_ratio']         =baths/beds
    row['total_rooms']        =beds+baths
    row['amenity_score']      =gym_v+pool+park
    row['luxury_score']       =gym_v*1.5+pool*2.0+park*1.0
    row['is_new']             =int(age<5)
    row['age_log']            =float(np.log1p(age))
    row['floor_ratio']        =flr/20.0
    row['is_ground_floor']    =int(flr==0)
    row['area_per_room']      =area/max(row['total_rooms'],1)
    row['area_sqft_sq']       =(area**2)/1e6
    row['bedroom_area']       =beds*area/1000
    row['size_per_bedroom']   =area/beds
    row['is_premium_location']=int(LOCATION_TIERS.get(inp.get('location',''),'')=='Premium')

    X=np.array([[row.get(c,0.0) for c in feature_cols]])
    X_sc=scaler.transform(X)
    return clip_price(float(model.predict(X_sc)[0]))

def predict_with_confidence(model, scaler, le_loc, le_furn, feature_cols, inp, margin=0.08):
    pred=predict_price(model,scaler,le_loc,le_furn,feature_cols,inp)
    low=clip_price(pred*(1-margin)); high=clip_price(pred*(1+margin))
    return {'predicted':pred,'low':low,'high':high,'band':get_price_band(pred),
            'formatted':fmt_price(pred),'low_fmt':fmt_price(low),'high_fmt':fmt_price(high)}

def save_model(results, le_loc, le_furn, path='models/propiq_model.pkl'):
    try:
        import joblib; os.makedirs(os.path.dirname(path),exist_ok=True)
        joblib.dump({'rf_model':results['rf_model'],'gb_model':results['gb_model'],
                     'lr_model':results['lr_model'],'scaler':results['scaler'],
                     'le_loc':le_loc,'le_furn':le_furn,
                     'feature_cols':results['feature_cols'],
                     'saved_at':datetime.now().isoformat(),'version':VERSION}, path)
        logger.info(f'Model saved → {path}'); return True
    except Exception as e:
        logger.error(f'Save failed: {e}'); return False

def load_model(path='models/propiq_model.pkl'):
    try:
        import joblib; art=joblib.load(path)
        logger.info(f'Model loaded from {path}'); return art
    except Exception as e:
        logger.error(f'Load failed: {e}'); return {}

def run_complete_pipeline(df, remove_outliers=False, save=False):
    info       =load_and_inspect(df)
    df_clean   =clean_data(df,remove_outliers=remove_outliers)
    df_eng,le_loc,le_furn=feature_engineering(df_clean)
    results    =train_models(df_eng)
    results.update({
        'overfit_report':overfitting_report(results),
        'corr':          get_correlation(df_eng),
        'loc_stats':     get_location_stats(df_clean),
        'seg_stats':     price_segment_analysis(df_clean),
        'furn_stats':    furnishing_analysis(df_clean),
        'bed_stats':     bedroom_analysis(df_clean),
        'info':          info,'le_loc':le_loc,'le_furn':le_furn,
        'df_clean':      df_clean,'df_eng':df_eng,
    })
    if save: save_model(results,le_loc,le_furn)
    return results