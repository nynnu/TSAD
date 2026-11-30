"""Score Stage1 test windows against train-only daily-phase and global profiles."""
from __future__ import annotations
import csv,json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
MTSAD=HERE.parents[2]
DATA=MTSAD/'mv_data'/'SMD'
STAGE1=MTSAD/'experiments'/'stage1_final'/'output'
DAY=1440;RADIUS=15

def phase_profile(cycles):
    c=cycles.shape[2];out=np.empty((DAY,c));offs=np.arange(-RADIUS,RADIUS+1)
    for ph in range(DAY):out[ph]=np.median(cycles[:,(ph+offs)%DAY,:].reshape(-1,c),axis=0)
    return out

def tail_surprise(dev,sorted_cal):
    n=len(sorted_cal)
    ix=np.searchsorted(sorted_cal,dev,side='left')
    p=(n-ix+1)/(n+1)
    return -np.log10(np.maximum(p,1/(n+1)))

def main():
    repeat={}
    with (HERE/'train_temporal_repeatability.csv').open(encoding='utf-8',newline='') as f:
        for r in csv.DictReader(f):
            if int(r['candidate_period_ticks'])==DAY:repeat[(r['entity'],int(r['channel']))]=r
    rows=[]
    for path in sorted((DATA/'train').glob('*.txt')):
        entity=path.stem;train=np.loadtxt(path,delimiter=',',dtype=float);test=np.loadtxt(DATA/'test'/f'{entity}.txt',delimiter=',',dtype=float)
        n,c=train.shape;n_days=n//DAY;cy=train[:n_days*DAY].reshape(n_days,DAY,c)
        n_fit=max(3,min(n_days-2,int(np.floor(n_days*.70))));fit=cy[:n_fit];cal=cy[n_fit:]
        prof=phase_profile(fit);fit_med=np.median(fit.reshape(-1,c),axis=0)
        cal_phase=(cal-prof[None,:,:]).reshape(-1,c)
        cal_global=(cal-fit_med[None,None,:]).reshape(-1,c)
        sorted_phase=[np.sort(np.abs(cal_phase[:,ch])) for ch in range(c)]
        sorted_global=[np.sort(np.abs(cal_global[:,ch])) for ch in range(c)]
        q99_phase=np.array([np.quantile(v,.99) for v in sorted_phase]);q99_global=np.array([np.quantile(v,.99) for v in sorted_global])
        ivs=json.loads((STAGE1/f'{entity}.json').read_text(encoding='utf-8'))['intervals']
        for idx,iv in enumerate(ivs,1):
            a=max(0,int(iv['start']));b=min(len(test),int(iv['end']))
            if b<=a:continue
            ticks=np.arange(a,b);phases=(n+ticks)%DAY
            for ci in iv['channels']:
                ch=int(ci['channel']);vals=test[a:b,ch]
                phase_dev=np.abs(vals-prof[phases,ch]);global_dev=np.abs(vals-fit_med[ch])
                ps=tail_surprise(phase_dev,sorted_phase[ch]);gs=tail_surprise(global_dev,sorted_global[ch])
                rep=repeat.get((entity,ch),{})
                rows.append({
                    'entity':entity,'interval':idx,'start':a,'end_exclusive':b,'length':b-a,'channel':ch,
                    'stage1_spike_score':ci.get('spike_score'),
                    'daily_fit_days':n_fit,'daily_holdout_days':len(cal),
                    'train_daily_raw_error_ratio':rep.get('holdout_raw_phase_mae_over_global_mae_median',''),
                    'train_daily_shape_error_ratio':rep.get('holdout_centered_shape_mae_over_zero_baseline_median',''),
                    'train_daily_shape_correlation':rep.get('holdout_shape_profile_correlation_median',''),
                    'daily_phase_max_tail_surprise':float(np.max(ps)),
                    'daily_phase_fraction_p_lt_0_01':float(np.mean(ps>=2.0)),
                    'daily_phase_median_tail_surprise':float(np.median(ps)),
                    'daily_phase_max_residual_over_holdout_q99':float(np.max(phase_dev)/max(q99_phase[ch],1e-12)),
                    'daily_phase_max_local_tick':int(a+np.argmax(ps)),
                    'global_max_tail_surprise':float(np.max(gs)),
                    'global_fraction_p_lt_0_01':float(np.mean(gs>=2.0)),
                    'global_median_tail_surprise':float(np.median(gs)),
                    'global_max_residual_over_holdout_q99':float(np.max(global_dev)/max(q99_global[ch],1e-12)),
                    'phase_minus_global_max_surprise':float(np.max(ps)-np.max(gs)),
                })
        print(f'{entity}: intervals={len(ivs)}',flush=True)
    out=HERE/'stage1_test_daily_phase_scores.csv'
    with out.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    meta={'data':'train/test values and Stage1 intervals; no GT labels read',
          'profile':'first ~70% complete 1440-tick train cycles; remaining complete cycles calibrate absolute residual tails',
          'test_phase':'assumes train and test are contiguous; phase=(train_length+test_tick) mod 1440; relative index only, no clock timestamp',
          'global_baseline':'same fit cycles pooled without phase',
          'tail_score':'empirical two-sided absolute-residual tail surprise; -log10 empirical p, with add-one correction',
          'caveats':['Window maxima depend on interval length.',
                     'Phase evidence should be interpreted together with its train holdout repeatability columns.',
                     'No labels used to build profiles or scores.']}
    (HERE/'daily_phase_test_method.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'candidate rows={len(rows)} output={out}')

if __name__=='__main__':main()
