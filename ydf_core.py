"""Extracted from supplied TQQQ_YDF_V3_1.ipynb cells 1, 2, 4 and 6.
Core feature/label/fit/predict logic preserved. Notebook display removed.
"""
import numpy as np
import pandas as pd
import ydf

TICKER, BENCH, H = "TQQQ", "QQQ", 5
PERIOD = "10y"
THRESHOLDS = [0.25, 0.30, 0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]
FIXED_TARGETS = {"down10":-.10,"down5":-.05,"up":0.,"plus1":.01,"plus2":.02,
                 "plus3":.03,"plus5":.05,"plus7":.07,"plus10":.10}
ATR_TARGETS = {"atr_down1":-1.,"atr_up05":.5,"atr_up1":1.,"atr_up15":1.5}
TARGETS = {**FIXED_TARGETS,**ATR_TARGETS}
DOWNSIDE = ["down10","down5","atr_down1"]
# +1/+2는 기존 모델 비교용, TQQQ 정책 탐색은 큰 폭 및 ATR 목표 중심.
LONG_TARGETS = ["up","plus3","plus5","plus7","plus10","atr_up05","atr_up1","atr_up15"]
FIXED_BINS=[f"b{i}" for i in range(10)]
ATR_BINS=[f"a{i}" for i in range(6)]
BIN_MAP={"down10":["b0"],"down5":["b0","b1"],"up":FIXED_BINS[3:],
         "plus1":FIXED_BINS[4:],"plus2":FIXED_BINS[5:],"plus3":FIXED_BINS[6:],
         "plus5":FIXED_BINS[7:],"plus7":FIXED_BINS[8:],"plus10":FIXED_BINS[9:],
         "atr_down1":["a0"],"atr_up05":ATR_BINS[3:],"atr_up1":ATR_BINS[4:],"atr_up15":ATR_BINS[5:]}
N_TRIALS = 100
TEST_START_DATE = "2025-01-02"  # V2와 같은 테스트 시작점; None이면 마지막 20%
TOP_ENSEMBLE = 3
NUM_THREADS = 2
DEFAULT_THRESHOLD = 0.55
MIN_VALID_TRADES = 10
ROUND_TRIP_COST = 0.001  # 0.1%, 진입/청산 각각 0.05%
INITIAL_CAPITAL = 30_000
WF_STEP = 20             # 거래일 기준, 약 월 1회
RUN_WALK_FORWARD = True
SEED = 42
SAVE_TO_DRIVE = False    # True면 마지막 셀에서 Drive 마운트
assert N_TRIALS >= 8
assert H >= 1 and WF_STEP >= 1 and 0 <= ROUND_TRIP_COST < 1



def build_data(px,bm,vix):
    c, v = px["Close"], px["Volume"]
    df = pd.DataFrame(index=px.index)
    df["ret_1d"] = c.pct_change()
    df["ret_5d"] = c.pct_change(5)
    df["ret_20d"] = c.pct_change(20)
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    df["rsi_14"] = 100 * up / (up + dn)
    ma20, sd20 = c.rolling(20).mean(), c.rolling(20).std()
    df["bb_pos"] = (c - (ma20 - 2*sd20)) / (4*sd20)
    df["ma50_gap"] = c / c.rolling(50).mean() - 1
    df["vol_ratio"] = v / v.rolling(20).mean()
    df["volat_20d"] = df["ret_1d"].rolling(20).std()
    df["rs_qqq_20d"] = df["ret_20d"] - bm["Close"].pct_change(20).reindex(df.index)

    BASE=list(df.columns)
    # B: 이동평균선 및 추세 (미래 데이터 사용 없음)
    for span in [20,60,200,300]:
        ema=c.ewm(span=span,adjust=False,min_periods=span).mean()
        df[f"ema{span}_gap"]=c/ema-1
        df[f"ema{span}_slope5"]=ema.pct_change(5)
    EMA=[x for x in df.columns if x not in BASE]
    # C: RSI 상승 다이버전스 프록시. 당일 신저가 vs 직전 10일 최저가의 RSI.
    # 확정 pivot을 미래 봉으로 찾지 않음.
    lo=px.Low.to_numpy(); rr=df.rsi_14.to_numpy()
    bull=np.zeros(len(df),dtype=float)
    for i in range(10,len(df)):
        j=i-10+int(np.argmin(lo[i-10:i]))
        bull[i]=float(lo[i]<lo[j] and np.isfinite(rr[j]) and rr[i]>rr[j])
    df["bull_div_proxy"]=pd.Series(bull,index=df.index).rolling(5,min_periods=1).max()
    df["rsi_delta5"]=df.rsi_14.diff(5)
    DIV=["bull_div_proxy","rsi_delta5"]
    # D: BB 이탈/복귀, 밴드폭
    df["bb_reentry"]=((df.bb_pos.shift(1)<0)&(df.bb_pos>=0)).astype(float)
    df["bb_width"]=4*sd20/ma20
    df["bb_width_change5"]=df.bb_width.pct_change(5)
    BB=["bb_reentry","bb_width","bb_width_change5"]
    # E: 거래량, CLV, 자금흐름
    df["rvol_prev20"]=v/v.shift(1).rolling(20).mean()
    df["clv"]=((2*c-px.High-px.Low)/(px.High-px.Low).replace(0,np.nan)).fillna(0)
    df["clv_vol5"]=(df.clv*v).rolling(5).sum()/v.rolling(5).sum()
    df["volume_change5"]=v.pct_change(5)
    VOL=["rvol_prev20","clv","clv_vol5","volume_change5"]
    # F: 시장 추세 + 상대강도
    bc=bm.Close.reindex(px.index)
    df["qqq_ret5"]=bc.pct_change(5,fill_method=None)
    df["rs_qqq_5d"]=df.ret_5d-df.qqq_ret5
    df["qqq_ema200_gap"]=bc/bc.ewm(span=200,adjust=False,min_periods=200).mean()-1
    df["qqq_vol20"]=bc.pct_change(fill_method=None).rolling(20).std()
    MARKET=["qqq_ret5","rs_qqq_5d","qqq_ema200_gap","qqq_vol20"]

    # I: TQQQ/QQQ/VIX 특화 추가 지표
    trange=pd.concat([(px.High-px.Low),(px.High-c.shift()).abs(),(px.Low-c.shift()).abs()],axis=1).max(axis=1)
    df["atr14_pct"]=trange.ewm(alpha=1/14,adjust=False,min_periods=14).mean()/c
    df["atr5_scale"]=df.atr14_pct*np.sqrt(H)
    df["qqq_ret1"]=bc.pct_change(fill_method=None)
    qd=bc.diff()
    qu=qd.clip(lower=0).ewm(alpha=1/14,adjust=False,min_periods=14).mean()
    qdn=(-qd.clip(upper=0)).ewm(alpha=1/14,adjust=False,min_periods=14).mean()
    df["qqq_rsi14"]=100*qu/(qu+qdn)
    for span in [20,60]:
        df[f"qqq_ema{span}_gap"]=bc/bc.ewm(span=span,adjust=False,min_periods=span).mean()-1
    df["qqq_dip2"]=(df.qqq_ret1<=-.02).astype(float)
    df["qqq_dip3"]=(df.qqq_ret1<=-.03).astype(float)
    neg=df.ret_1d.lt(0)
    df["tqqq_down_streak"]=neg.groupby((~neg).cumsum()).cumsum().astype(float)
    df["qqq_drawdown252"]=bc/bc.rolling(252).max()-1
    df["tqqq_drawdown252"]=c/c.rolling(252).max()-1
    df["vix_close"]=vix.Close.reindex(px.index)
    df["vix_change1"]=df.vix_close.pct_change(fill_method=None)
    df["vix_change5"]=df.vix_close.pct_change(5,fill_method=None)
    LEV=["atr14_pct","atr5_scale","qqq_ret1","qqq_rsi14","qqq_ema20_gap","qqq_ema60_gap",
         "qqq_dip2","qqq_dip3","tqqq_down_streak","qqq_drawdown252","tqqq_drawdown252",
         "vix_close","vix_change1","vix_change5"]
    GROUPS={"A":BASE,"B":BASE+EMA,"C":BASE+EMA+DIV,"D":BASE+EMA+BB,
            "E":BASE+EMA+VOL,"F":BASE+EMA+MARKET,
            "G":BASE+EMA+DIV+BB+VOL+MARKET,
            "I":BASE+EMA+DIV+BB+VOL+MARKET+LEV}
    features=GROUPS["I"]
    df=df[features].replace([np.inf,-np.inf],np.nan).dropna()
    df=df.loc[df.atr5_scale>0]
    latest=df.tail(1)
    if latest.empty or latest.index[-1]!=px.index[-1]:
        raise RuntimeError("최신 확정 TQQQ/QQQ/VIX 거래일 데이터 누락. 데이터 갱신 후 실행.")
    dates=pd.Series(px.index,index=px.index)
    meta=pd.DataFrame({"fwd":c.shift(-H)/c-1,"entry_date":dates.shift(-1),"exit_date":dates.shift(-H),
                       "entry_price":px.Open.shift(-1),"exit_price":c.shift(-H),"signal_close":c})
    data=df.join(meta).dropna()
    r=data.fwd
    z=r/data.atr5_scale
    data["atr_normalized_fwd"]=z
    data["target"]=np.select([r<=-.10,r<=-.05,r<=0,r<.01,r<.02,r<.03,r<.05,r<.07,r<.10],
                             FIXED_BINS[:-1],default=FIXED_BINS[-1])
    data["target_atr"]=np.select([z<=-1,z<=0,z<.5,z<1,z<1.5],ATR_BINS[:-1],default=ATR_BINS[-1])
    for k,bins in BIN_MAP.items():
        data["actual_"+k]=data["target_atr" if k in ATR_TARGETS else "target"].isin(bins).astype(int)
    # 정답과 직접 조건 일치 검사 (경계 포함)
    for k,lvl in TARGETS.items():
        x=z if k in ATR_TARGETS else r
        expected=(x<=lvl) if k in DOWNSIDE else ((x>0) if k=="up" else (x>=lvl))
        assert np.array_equal(data["actual_"+k].to_numpy(),expected.to_numpy())
    data["trade_gross"]=data.exit_price/data.entry_price-1
    fee=ROUND_TRIP_COST/2
    data["trade_net"]=(1+data.trade_gross)*(1-fee)/(1+fee)-1
    assert (data.exit_date>=data.entry_date).all() and (data.entry_date>data.index).all()
    return df, data, GROUPS

DEFAULT_PARAMS=dict(num_trees=300,max_depth=3,shrinkage=.02,min_examples=10)
def fit_group(group,tr,va,params,GROUPS):
    models={}
    for label in ["target","target_atr"]:
        cols=GROUPS[group]+[label]
        if tr[label].nunique()<2: raise ValueError(f"{group}:{label} classes 부족")
        models[label]=ydf.GradientBoostedTreesLearner(label=label,task=ydf.Task.CLASSIFICATION,
            random_seed=SEED,num_threads=NUM_THREADS,**params).train(tr[cols],valid=va[cols])
    return models

def predict_one(model,group,frame,classes,GROUPS):
    labels=list(model.label_classes())
    p=np.asarray(model.predict(frame[GROUPS[group]]),dtype=float)
    if len(labels)==2 and (p.ndim==1 or p.shape[1]==1):
        p=p.reshape(-1);p=np.column_stack([1-p,p])
    assert p.shape==(len(frame),len(labels)) and set(labels)<=set(classes)
    assert np.isfinite(p).all() and (p>=-1e-6).all() and np.allclose(p.sum(axis=1),1,atol=1e-4)
    p=np.maximum(p,0);p/=p.sum(axis=1,keepdims=True)
    # 학습 기간에 한 번도 관측되지 않은 클래스는 0으로 표시.
    return pd.DataFrame(p,index=frame.index,columns=labels).reindex(columns=classes,fill_value=0)

def predict_group(models,group,frame,GROUPS):
    return pd.concat([predict_one(models["target"],group,frame,FIXED_BINS,GROUPS),
                      predict_one(models["target_atr"],group,frame,ATR_BINS,GROUPS)],axis=1)

def targets_from_bins(p):
    out=pd.DataFrame({f"p_{k}":p[bins].sum(axis=1) for k,bins in BIN_MAP.items()},index=p.index)
    assert ((out.to_numpy()>=-1e-8)&(out.to_numpy()<=1+1e-8)).all()
    for chain in [["up","plus1","plus2","plus3","plus5","plus7","plus10"],["atr_up05","atr_up1","atr_up15"],["down5","down10"]]:
        assert (np.diff(out[["p_"+k for k in chain]].to_numpy(),axis=1)<=1e-8).all()
    assert (out.p_up+out.p_down5<=1+1e-8).all()
    return out.clip(0,1)

def scored(frame,bins):
    return frame.join(bins.add_prefix("bin_")).join(targets_from_bins(bins))


def history_split(hist):
    cut=int(len(hist)*.85)
    va=hist.iloc[cut:]
    tr=hist.iloc[:cut].loc[lambda x:x.exit_date<va.index[0]]
    assert len(tr)>=100 and len(va)>=30 and tr.exit_date.max()<va.index.min()
    return tr,va

