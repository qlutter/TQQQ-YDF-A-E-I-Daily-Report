"""Daily close signal and forward-only paper portfolio (no broker integration)."""
import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import exchange_calendars as xc
import numpy as np
import pandas as pd
import ydf
import yfinance as yf
from ydf_core import build_data, history_split, fit_group, predict_group, targets_from_bins

ROOT = Path(__file__).resolve().parent
SEED = ROOT / 'seed'
CFG = json.loads((SEED / 'config.json').read_text())
H = CFG['horizon']
FEE = CFG['round_trip_cost']/2
INITIAL = CFG['initial_capital']
GROUPS = ('A','E','I')
COLS = ['Open','High','Low','Close','Volume']
POLICIES = pd.read_csv(SEED/'policy_rules.csv').query("method == 'WF'").set_index('model')
CAL = xc.get_calendar('XNYS')

def day(x): return pd.Timestamp(x).strftime('%Y-%m-%d')
def idx(x): return pd.Timestamp(x)
def load_seed(k):
    return pd.read_csv(SEED/f'prices_{k}.csv', index_col='Date', parse_dates=True).sort_index()

def expected_session(now):
    now = pd.Timestamp(now).tz_convert('UTC')
    ny = now.tz_convert('America/New_York').date()
    s = CAL.date_to_session(pd.Timestamp(ny), direction='previous')
    if now < CAL.session_close(s)+pd.Timedelta(minutes=20):
        s = CAL.previous_session(s)
    return s

def validate_prices(p, start, end, k):
    p=p[COLS].sort_index()
    p=p.loc[~p.index.duplicated(keep='last')]
    need = CAL.sessions_in_range(start,end)
    miss=need.difference(p.index)
    if len(miss): raise RuntimeError(f'{k}: missing sessions {list(map(day,miss[-8:]))}')
    p=p.loc[need]
    if not np.isfinite(p.to_numpy()).all() or (p[COLS[:4]]<=0).any().any() or (p.Volume<0).any():
        raise RuntimeError(f'{k}: invalid OHLCV')
    if (p.High<p.Low).any() or (p.High+1e-6<p[['Open','Close']].max(axis=1)).any() or (p.Low-1e-6>p[['Open','Close']].min(axis=1)).any():
        raise RuntimeError(f'{k}: invalid price range')
    return p

def get_prices(asof, offline=False):
    results=[]
    for k,symbol in [('TQQQ','TQQQ'),('QQQ','QQQ'),('VIX','^VIX')]:
        seed=load_seed(k)
        start=seed.index.min()
        if offline:
            p=seed.loc[:asof]
            if p.index[-1]!=asof: raise RuntimeError('offline date absent')
            results.append(p)
            continue
        # Full refresh keeps historical adjusted prices on one basis (split/dividend revisions).
        error=None
        for attempt in range(3):
            try:
                p=yf.Ticker(symbol).history(start=day(start),end=day(asof+pd.Timedelta(days=1)),
                                             auto_adjust=True,raise_errors=True)
                ix=pd.DatetimeIndex(p.index)
                if ix.tz is not None: ix=ix.tz_convert('America/New_York').tz_localize(None)
                p.index=ix.normalize()
                results.append(validate_prices(p,start,asof,k))
                break
            except Exception as e:
                error=e
                if attempt<2: time.sleep(10*(attempt+1))
        else: raise RuntimeError(f'{symbol}: refresh failed: {error}')
    return results

def parity():
    f,d,g=build_data(*(load_seed(k) for k in ['TQQQ','QQQ','VIX']))
    assert g==CFG['feature_groups']
    for name in ('policy','test'):
        a=pd.read_csv(SEED/f'predictions_{name}_WF_A.csv',parse_dates=['Date'],index_col='Date')
        np.testing.assert_allclose(f.loc[a.index,g['I']],a[g['I']],atol=1e-9,rtol=1e-9)
        for label in ['target','target_atr']:
            assert d.loc[a.index,label].equals(a[label])
        np.testing.assert_allclose(d.loc[a.index,'trade_net'],a.trade_net,atol=1e-9)
    print('701 historical rows: feature, label and net-return parity passed')

def session_after(s,n): return CAL.session_offset(idx(s),n)
def state_new():
    return {'version':1,'last_signal':None,'last_model_asof':None,'first_session':None,
            'signals':[], 'trades':[], 'equity':[], 'accounts':{g:{'cash':INITIAL,'position':None,'peak':INITIAL} for g in GROUPS}}
def write_json(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    os.replace(tmp,path)

def settle(state, px, asof):
    # Process only actually issued plans. Never invent historical signals after outages.
    past=state['last_signal']
    if not past: return
    sessions=px.index[(px.index>idx(past))&(px.index<=asof)]
    for s in sessions:
        for g,a in state['accounts'].items():
            p=a['position']; evt='NONE'
            if p and day(s)==p['entry_date']:
                p['filled']=True
                evt='PAPER_ENTRY'
            if p and p['filled'] and day(s)>=p['exit_date']:
                # Current adjusted price basis for both entry and exit.
                entry=float(px.loc[idx(p['entry_date']),'Open'])
                exit=float(px.loc[idx(p['exit_date']),'Close'])
                before=a['cash']
                after=before*exit/entry*(1-FEE)/(1+FEE)
                state['trades'].append(dict(model=g,**p,entry_price=entry,exit_price=exit,
                    capital_before=before,capital_after=after,net_return=after/before-1))
                a['cash']=after;a['position']=None;p=None;evt='PAPER_EXIT'
            value=a['cash']
            if p and p['filled']:
                value*=float(px.loc[s,'Close'])/float(px.loc[idx(p['entry_date']),'Open'])/(1+FEE)
            a['peak']=max(a['peak'],value)
            state['equity'].append(dict(date=day(s),model=g,equity=value,
                drawdown=value/a['peak']-1,event=evt))

def get_models(state, hist, groups, asof, out, cadence, offline):
    saved=state['last_model_asof']
    seed_asof=day(CFG['data_end'])
    trained_dir=out/'models'/day(asof if saved is None else saved)
    if saved and idx(saved)>asof: raise RuntimeError('state chronology invalid')
    due = saved is None or len(CAL.sessions_in_range(idx(saved),asof))-1>=cadence
    if saved is None and day(asof)==seed_asof:
        due=False; saved=seed_asof
    if due:
        tr,va=history_split(hist)
        assert va.exit_date.max()<=asof
        models={g:fit_group(g,tr,va,CFG['best_params'][g],groups) for g in GROUPS}
        import shutil
        trained_dir=out/'models'/day(asof)
        trained_dir.parent.mkdir(parents=True,exist_ok=True)
        tmp=out/'models_next'
        if tmp.exists(): shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        for g,m in models.items():
            for label,sub in m.items(): sub.save(str(tmp/f'latest_ydf_{g}_{label}'))
        if trained_dir.exists(): shutil.rmtree(trained_dir)
        tmp.rename(trained_dir)
        return models,day(asof),f'RETRAINED: {len(tr)} train / {len(va)} validation; labels through {day(hist.exit_date.max())}'
    source=trained_dir if trained_dir.exists() else SEED if saved==seed_asof else trained_dir
    models={g:{k:ydf.load_model(str(source/f'latest_ydf_{g}_{k}')) for k in ('target','target_atr')} for g in GROUPS}
    return models,saved,'ORIGINAL_SEED' if source==SEED else 'REUSED'

def issue(state, px, asof, probabilities, model_asof, status, scale, allow_entry=True):
    if state['last_signal']==day(asof): return
    if state['first_session'] is None:
        state['first_session']=day(asof)
        for g in GROUPS:
            state['equity'].append(dict(date=day(asof),model=g,equity=INITIAL,drawdown=0.,event='START'))
    for g in GROUPS:
        a=state['accounts'][g]; p=a['position']
        rule=POLICIES.loc[g]; target=rule.target; threshold=float(rule.threshold)
        prob=probabilities[g]; qualifies=bool(rule.eligible) and prob['p_'+target]>=threshold
        closed=any(t['model']==g and t['exit_date']==day(asof) for t in state['trades'])
        if p: action='HOLD' if p['filled'] else 'PENDING_ENTRY'
        elif qualifies and allow_entry:
            action='EXIT + BUY_NEXT_OPEN' if closed else 'BUY_NEXT_OPEN'
            p={'signal_date':day(asof),'entry_date':day(session_after(asof,1)),
               'exit_date':day(session_after(asof,H)),'filled':False,'target':target,
               'threshold':threshold,'probability':prob['p_'+target],'model_asof':model_asof}
            a['position']=p
        else: action='EXIT' if closed else ('MISSED_ENTRY_WINDOW' if qualifies and not allow_entry else 'WAIT')
        state['signals'].append(dict(date=day(asof),model=g,action=action,
            target=target,threshold=threshold,qualifies=qualifies,close=float(px.loc[asof,'Close']),
            required_return=0. if target=='up' else .5*scale,
            required_close=float(px.loc[asof,'Close'])*(1+(0 if target=='up' else .5*scale)),
            model_asof=model_asof,training_status=status,entry_date=p['entry_date'] if p else None,
            exit_date=p['exit_date'] if p else None,**prob))
    state['last_signal']=day(asof)
    state['last_model_asof']=model_asof

def report(state, px, asof, out, report_date, fresh):
    sig=pd.DataFrame(state['signals']); eq=pd.DataFrame(state['equity']); trades=pd.DataFrame(state['trades'])
    sig.to_csv(out/'signals.csv',index=False)
    start=session_after(state['first_session'],1)
    eq['benchmark_equity']=[INITIAL if idx(d)<start else INITIAL*float(px.loc[idx(d),'Close'])/float(px.loc[start,'Open'])/(1+FEE) for d in eq.date]
    eq.to_csv(out/'equity.csv',index=False)
    trades.to_csv(out/'trades.csv',index=False)
    last=sig[sig.date==day(asof)]
    lines=[f'TQQQ A/E/I | 한국 {report_date} | 미국 확정 종가 {day(asof)}',
           f'TQQQ 종가: ${px.loc[asof,"Close"]:.2f} (수정주가)',
           '새 거래일 신호' if fresh else '새 거래일 없음 또는 재실행: 기존 신호 유지 (새 매수 아님)',
           '모의거래 / 자동 주문 없음. 확률 기준 충족 시 다음 거래일 시가, 5번째 거래일 종가 청산.',
           '']
    metrics=[]
    for row in last.to_dict('records'):
        g=row['model']; a=state['accounts'][g]; e=eq[eq.model==g].iloc[-1]
        ts=[t for t in state['trades'] if t['model']==g]
        wins=sum(t['net_return']>0 for t in ts)
        dd=eq.loc[eq.model==g,'drawdown'].min()
        ge=eq[eq.model==g]
        daily_ret=float(ge.equity.iloc[-1]/ge.equity.iloc[-2]-1) if len(ge)>1 else 0.
        metrics.append(dict(date=day(asof),model=g,equity=float(e.equity),daily_return=daily_ret,total_return=float(e.equity/INITIAL-1),mdd=float(dd),closed_trades=len(ts),win_rate=wins/len(ts) if ts else None,realized_pnl=a['cash']-INITIAL,unrealized_pnl=float(e.equity-a['cash'])))
        display_action=row['action'] if fresh else f"NO_NEW_SIGNAL (기존 {row['action']})"
        lines += [f"[{g}] {display_action} | {row['target']} 확률 {row['p_'+row['target']]:.2%} / 기준 {row['threshold']:.0%}",
                  f"  상승 {row['p_up']:.2%} | +3% {row['p_plus3']:.2%} | +5% {row['p_plus5']:.2%} | -5% 이하 {row['p_down5']:.2%} | ATR0.5 {row['p_atr_up05']:.2%}",
                  f"  모델 기준일 {row['model_asof']} | {row['training_status']}",
                  f"  예정 진입 {row['entry_date'] or '-'} / 청산 {row['exit_date'] or '-'}",
                  f"  목표 종가 {'>' if row['target']=='up' else '>='} ${row['required_close']:.2f} (신호일 종가 기준)",
                  ('  다음 미국 거래일 종가에 예정 청산' if row['exit_date']==day(session_after(asof,1)) else '  신규 진입 금지: 보유 중' if row['action']=='HOLD' else ''),
                  f"  평가액 ${e.equity:,.2f} | 일간 {daily_ret:+.2%} | 누적 {e.equity/INITIAL-1:+.2%} | MDD {dd:.2%} | 완료 {len(ts)}건 / 승률 {f'{wins/len(ts):.1%}' if ts else 'N/A'}",'']
    pd.DataFrame(metrics).to_csv(out/'metrics.csv',index=False)
    # Forward probability scoring only after actual 5-day outcome is known.
    scores=[]
    for r in state['signals']:
        exit=session_after(r['date'],H)
        if exit>asof or exit not in px.index: continue
        actual_return=float(px.loc[exit,'Close']/px.loc[idx(r['date']),'Close']-1)
        # ATR threshold was recorded as required_close / signal_close; preserve issued target.
        hit=actual_return>0 if r['target']=='up' else actual_return>=r.get('required_return',r['required_close']/r['close']-1)
        scores.append(dict(date=r['date'],model=r['model'],target=r['target'],probability=r['p_'+r['target']],
                           actual_return=actual_return,hit=int(hit),brier=(r['p_'+r['target']]-int(hit))**2))
    pd.DataFrame(scores).to_csv(out/'forecast_scores.csv',index=False)
    for g in GROUPS:
        ss=[s for s in scores if s['model']==g]
        if ss: lines.append(f"{g} 확정 예측 {len(ss)}건 | Brier {np.mean([s['brier'] for s in ss]):.4f}")
    # Benchmark from first issued signal (next open); mark daily.
    start=session_after(state['first_session'],1)
    if start<=asof:
        bh=px.loc[asof,'Close']/px.loc[start,'Open']/(1+FEE)-1
        lines.append(f'TQQQ 매수·보유 비교(모의, 평가 기준): {bh:+.2%}')
    lines += ['', '성과는 발행 후 모의거래만 집계. 실제 체결가·수익률과 다를 수 있음.',
              '5일 종가 대비 확률은 다음 시가 진입 수익률과 동일하지 않습니다.']
    (out/'report.txt').write_text('\n'.join(lines),encoding='utf-8')
    print('\n'.join(lines))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--offline',action='store_true')
    ap.add_argument('--asof',help='offline seed replay date only')
    ap.add_argument('--out',type=Path,default=ROOT/'runtime')
    ap.add_argument('--retrain-every',type=int,default=1)
    ap.add_argument('--parity-only',action='store_true')
    args=ap.parse_args()
    if args.parity_only: parity();return
    if args.retrain_every<1: raise ValueError('retrain-every must be >=1')
    if args.asof and not args.offline: raise ValueError('--asof requires offline')
    now=datetime.now(ZoneInfo('Asia/Seoul'))
    asof=idx(args.asof or CFG['data_end']) if args.offline else expected_session(now)
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    if args.offline and out==ROOT/'runtime': raise ValueError('offline requires separate --out')
    parity()
    px,bm,vix=get_prices(asof,args.offline)
    if any(p.index[-1]!=asof for p in (px,bm,vix)): raise RuntimeError('stale data')
    f,hist,groups=build_data(px,bm,vix)
    assert groups==CFG['feature_groups'] and f.index[-1]==asof
    file=out/'state.json'
    state=json.loads(file.read_text()) if file.exists() else state_new()
    if state.get('version')!=1 or set(state['accounts'])!=set(GROUPS): raise RuntimeError('incompatible state schema')
    if state['last_signal'] and idx(state['last_signal'])>asof: raise RuntimeError('state newer than data')
    fresh=state['last_signal']!=day(asof)
    if fresh:
        settle(state,px,asof)
        models,model_asof,status=get_models(state,hist,groups,asof,out,args.retrain_every,args.offline)
        prob={g:{k:float(v) for k,v in targets_from_bins(predict_group(models[g],g,f.tail(1),groups)).iloc[0].items()} for g in GROUPS}
        allow_entry=args.offline or pd.Timestamp(now).tz_convert('UTC') < CAL.session_open(session_after(asof,1))
        issue(state,px,asof,prob,model_asof,status,float(f.atr5_scale.iloc[-1]),allow_entry)
    report(state,px,asof,out,now.date().isoformat(),fresh)
    for k,p in [('TQQQ',px),('QQQ',bm),('VIX',vix)]: p.to_csv(out/f'prices_{k}.csv',index_label='Date')
    write_json(file,state)
    import shutil
    for d in (out/'models').glob('*'):
        if d.is_dir() and d.name!=state['last_model_asof']: shutil.rmtree(d)

if __name__=='__main__':main()
