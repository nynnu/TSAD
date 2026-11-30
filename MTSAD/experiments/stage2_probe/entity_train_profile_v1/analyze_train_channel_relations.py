"""Train-only cross-channel relation discovery with daily-phase control.

For every entity, compare stable lagged relations among channel changes before
and after removing a train-learned 1440-tick phase profile. Fit relations are
discovered on the first ~70% complete daily cycles and checked on later cycles.
No test data or labels are loaded.
"""
from __future__ import annotations
import csv, json
from pathlib import Path
import numpy as np
from scipy.stats import rankdata

HERE=Path(__file__).resolve().parent
MTSAD=HERE.parents[2]
TRAIN_DIR=MTSAD/'mv_data'/'SMD'/'train'
PERIOD=1440
PHASE_RADIUS=15
MAX_LAG=5
MIN_ABS_RHO=0.35
FIT_DAY_SUPPORT=0.70
SIGN_SUPPORT=0.75
LAG_TOLERANCE=1


def phase_profile(cycles: np.ndarray) -> np.ndarray:
    days,period,channels=cycles.shape
    out=np.empty((period,channels),dtype=float)
    offsets=np.arange(-PHASE_RADIUS,PHASE_RADIUS+1)
    for phase in range(period):
        idx=(phase+offsets)%period
        out[phase]=np.median(cycles[:,idx,:].reshape(-1,channels),axis=0)
    return out


def best_lag_by_pair(delta: np.ndarray) -> tuple[np.ndarray,np.ndarray]:
    """Daily Spearman-like best corr for pair i<j; positive lag means i leads j."""
    n,channels=delta.shape
    ranks=rankdata(delta,axis=0)
    lag_values=np.arange(-MAX_LAG,MAX_LAG+1)
    cors=[]
    for lag in lag_values:
        if lag>0: peer,target=ranks[:-lag],ranks[lag:]
        elif lag<0: peer,target=ranks[-lag:],ranks[:lag]
        else: peer=target=ranks
        peer=peer-peer.mean(axis=0,keepdims=True)
        target=target-target.mean(axis=0,keepdims=True)
        denom=np.linalg.norm(peer,axis=0)[:,None]*np.linalg.norm(target,axis=0)[None,:]
        corr=(peer.T@target)/np.maximum(denom,1e-12)
        cors.append(corr)
    cors=np.stack(cors) # lag, peer, target
    abs_c=np.abs(cors)
    # np.argmax picks the first lag on ties; relation confidence is separately
    # checked on held-out days to avoid promoting unstable lead/lag ties.
    ix=np.argmax(abs_c,axis=0)
    best=np.take_along_axis(cors,ix[None,:,:],axis=0)[0]
    best_lag=lag_values[ix]
    return best,best_lag


def summarize_relation(fit_corrs,fit_lags,hold_corrs,hold_lags,i,j):
    fr=fit_corrs[:,i,j]; fl=fit_lags[:,i,j]
    strong=np.abs(fr)>=MIN_ABS_RHO
    nstrong=int(strong.sum())
    need=max(3,int(np.ceil(FIT_DAY_SUPPORT*len(fr))))
    stable=False; sign=0; lag=0; strength=float(np.median(np.abs(fr[strong]))) if nstrong else 0.0
    sign_frac=0.0; lag_frac=0.0
    if nstrong>=need:
        signs=np.sign(fr[strong]); sign=int(np.sign(np.median(signs)))
        sign_frac=float(np.mean(signs==sign))
        lag=int(np.rint(np.median(fl[strong])))
        lag_frac=float(np.mean(np.abs(fl[strong]-lag)<=LAG_TOLERANCE))
        stable=(sign_frac>=SIGN_SUPPORT and lag_frac>=SIGN_SUPPORT and strength>=MIN_ABS_RHO)
    hc=hold_corrs[:,i,j]; hl=hold_lags[:,i,j]
    if stable:
        matches=(np.abs(hc)>=MIN_ABS_RHO)&(np.sign(hc)==sign)&(np.abs(hl-lag)<=LAG_TOLERANCE)
        hold_match=float(np.mean(matches))
        hold_strength=float(np.median(np.abs(hc)))
        hold_sign=float(np.mean(np.sign(hc[np.abs(hc)>=MIN_ABS_RHO])==sign)) if np.any(np.abs(hc)>=MIN_ABS_RHO) else 0.0
    else:
        hold_match=None; hold_strength=float(np.median(np.abs(hc))); hold_sign=None
    return dict(stable=stable,sign=sign,lag=lag,fit_strength=strength,
                fit_strong_days=nstrong,fit_days=len(fr),fit_sign_support=sign_frac,
                fit_lag_support=lag_frac,holdout_match_fraction=hold_match,
                holdout_median_abs_rho=hold_strength,holdout_sign_support=hold_sign,
                holdout_days=len(hc))


def daily_relations(delta_days: np.ndarray):
    corr=[]; lags=[]
    for day in delta_days:
        c,l=best_lag_by_pair(day)
        corr.append(c);lags.append(l)
    return np.stack(corr),np.stack(lags)


def main():
    pair_rows=[]; summary_rows=[]
    for path in sorted(TRAIN_DIR.glob('*.txt')):
        entity=path.stem
        x=np.loadtxt(path,delimiter=',',dtype=float)
        n,channels=x.shape
        n_days=n//PERIOD
        if n_days<5: continue
        cycles=x[:n_days*PERIOD].reshape(n_days,PERIOD,channels)
        n_fit=max(3,min(n_days-2,int(np.floor(n_days*.70))))
        fit=cycles[:n_fit];hold=cycles[n_fit:]
        profile=phase_profile(fit)
        # Raw differences are split by day, excluding day-boundary jumps.
        raw_fit=np.diff(fit,axis=1); raw_hold=np.diff(hold,axis=1)
        # Leave-one-day-out phase subtraction for fit relations; held-out days
        # always use a profile built only from fit days.
        resid_fit=[]
        for d in range(n_fit):
            ref=phase_profile(np.delete(fit,d,axis=0))
            resid_fit.append(fit[d]-ref)
        resid_fit=np.stack(resid_fit)
        resid_hold=hold-profile[None,:,:]
        phase_fit=np.diff(resid_fit,axis=1); phase_hold=np.diff(resid_hold,axis=1)
        relation_sets={
            'raw':(raw_fit,raw_hold),
            'daily_phase_removed':(phase_fit,phase_hold),
        }
        all_metrics={}
        for name,(fit_days,hold_days) in relation_sets.items():
            fc,fl=daily_relations(fit_days)
            hc,hl=daily_relations(hold_days)
            metrics={}
            for i in range(channels):
                for j in range(i+1,channels):
                    metrics[(i,j)]=summarize_relation(fc,fl,hc,hl,i,j)
            all_metrics[name]=metrics
        for i in range(channels):
            for j in range(i+1,channels):
                r=all_metrics['raw'][(i,j)]; s=all_metrics['daily_phase_removed'][(i,j)]
                pair_rows.append({
                    'entity':entity,'channel_i':i,'channel_j':j,
                    'raw_fit_stable':r['stable'],'raw_sign_i_to_j':r['sign'] if r['stable'] else '',
                    'raw_lag_i_leads_j_ticks':r['lag'] if r['stable'] else '',
                    'raw_fit_median_abs_rho':r['fit_strength'],'raw_fit_supported_days':r['fit_strong_days'],
                    'raw_fit_sign_support':r['fit_sign_support'],'raw_fit_lag_support':r['fit_lag_support'],
                    'raw_holdout_relation_match_fraction':r['holdout_match_fraction'],
                    'raw_holdout_median_abs_rho':r['holdout_median_abs_rho'],
                    'phase_removed_fit_stable':s['stable'],'phase_removed_sign_i_to_j':s['sign'] if s['stable'] else '',
                    'phase_removed_lag_i_leads_j_ticks':s['lag'] if s['stable'] else '',
                    'phase_removed_fit_median_abs_rho':s['fit_strength'],'phase_removed_fit_supported_days':s['fit_strong_days'],
                    'phase_removed_fit_sign_support':s['fit_sign_support'],'phase_removed_fit_lag_support':s['fit_lag_support'],
                    'phase_removed_holdout_relation_match_fraction':s['holdout_match_fraction'],
                    'phase_removed_holdout_median_abs_rho':s['holdout_median_abs_rho'],
                    'fit_days':n_fit,'holdout_days':len(hold),
                })
        for name in relation_sets:
            stable=[m for m in all_metrics[name].values() if m['stable']]
            validated=[m for m in stable if m['holdout_match_fraction'] is not None]
            summary_rows.append({
                'entity':entity,'relation_view':name,'fit_days':n_fit,'holdout_days':len(hold),
                'possible_channel_pairs':channels*(channels-1)//2,'fit_stable_pairs':len(stable),
                'stable_pairs_holdout_match_median':float(np.median([m['holdout_match_fraction'] for m in validated])) if validated else '',
                'stable_pairs_match_ge_60pct':sum(m['holdout_match_fraction']>=.60 for m in validated),
                'stable_pairs_with_holdout_validation':len(validated),
            })
        print(f'{entity}: fit_days={n_fit}, holdout_days={len(hold)}, '
              f"raw_stable={sum(m['stable'] for m in all_metrics['raw'].values())}, "
              f"phase_removed_stable={sum(m['stable'] for m in all_metrics['daily_phase_removed'].values())}",flush=True)
    def write_csv(name,rows):
        with (HERE/name).open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    write_csv('train_channel_pair_relations.csv',pair_rows)
    write_csv('train_channel_relation_summary.csv',summary_rows)
    info={
        'data':'SMD train only; no test or GT labels read',
        'period_ticks':PERIOD,'phase_profile_radius_ticks':PHASE_RADIUS,
        'phase_profile':'daily median pattern fit on first ~70% complete daily cycles; actual wall-clock phase unavailable',
        'fit_phase_residuals':'leave-one-day-out profile subtraction',
        'channels_compared':'first differences; Spearman correlation across each complete day',
        'lag_range_ticks':[-MAX_LAG,MAX_LAG],
        'positive_lag_definition':'channel_i changes precede channel_j by this many ticks',
        'fit_relation_rule':{'min_abs_daily_rho':MIN_ABS_RHO,'min_fit_day_fraction':FIT_DAY_SUPPORT,
                             'min_sign_support':SIGN_SUPPORT,'lag_tolerance_ticks':LAG_TOLERANCE},
        'holdout':'later complete train days; relation lag and sign are checked against the fit signature',
        'caveats':['Pairwise association is descriptive, not causal.',
                   'Daily phase removal separates repeated within-day profile from remaining co-movement; it does not remove all shared drivers.',
                   'The candidate lag range is local (±5 ticks); longer delays are not assessed.',
                   'Thresholds are exploratory and should not be interpreted as calibrated anomaly cutoffs.']}
    (HERE/'train_channel_relation_method.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'pair rows={len(pair_rows)} summary rows={len(summary_rows)}')

if __name__=='__main__':main()
