"""Train-only repeat-pattern and chronological stability audit for SMD.

No test series or labels are read. Candidate periods are exploratory and are
not selected using the holdout portion.
"""
from __future__ import annotations
import csv, json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
MTSAD = HERE.parents[2]
TRAIN_DIR = MTSAD / 'mv_data' / 'SMD' / 'train'
PERIODS = (144, 288, 360, 480, 720, 1440)
FIT_CYCLE_FRACTION = 0.70


def phase_profile(cycles: np.ndarray, period: int, radius: int) -> np.ndarray:
    """Median profile [phase, channel], pooled over fit cycles and nearby phases."""
    n_channels = cycles.shape[2]
    out = np.empty((period, n_channels), dtype=float)
    offsets = np.arange(-radius, radius + 1)
    for phase in range(period):
        phases = (phase + offsets) % period
        vals = cycles[:, phases, :].reshape(-1, n_channels)
        out[phase] = np.median(vals, axis=0)
    return out


def safe_ratio(a: float, b: float):
    return float(a / b) if np.isfinite(a) and np.isfinite(b) and b > 1e-12 else None


def column_nanmedian(a: np.ndarray) -> np.ndarray:
    out=np.full(a.shape[1],np.nan,dtype=float)
    for j in range(a.shape[1]):
        v=a[:,j]
        v=v[np.isfinite(v)]
        if len(v): out[j]=float(np.median(v))
    return out


def main():
    repeat_rows=[]; stability_rows=[]; entity_period_rows=[]
    for path in sorted(TRAIN_DIR.glob('*.txt')):
        entity=path.stem
        x=np.loadtxt(path, delimiter=',', dtype=float)
        n, n_channels=x.shape
        for period in PERIODS:
            n_cycles=n//period
            if n_cycles < 5: continue
            usable=x[:n_cycles*period].reshape(n_cycles,period,n_channels)
            n_fit=max(2,int(np.floor(n_cycles*FIT_CYCLE_FRACTION)))
            n_fit=min(n_fit,n_cycles-2)
            fit=usable[:n_fit]
            cal=usable[n_fit:]
            radius=max(1,int(round(period/96)))
            phase=np.arange(period)
            raw_profile=phase_profile(fit,period,radius)
            global_med=np.median(fit.reshape(-1,n_channels),axis=0)
            fit_centered=fit-np.median(fit,axis=1,keepdims=True)
            centered_profile=phase_profile(fit_centered,period,radius)
            raw_ratios=[]; centered_ratios=[]; corr_values=[]
            raw_phase_mae=np.mean(np.abs(cal-raw_profile[None,:,:]),axis=1)
            raw_global_mae=np.mean(np.abs(cal-global_med[None,None,:]),axis=1)
            cal_centered=cal-np.median(cal,axis=1,keepdims=True)
            centered_phase_mae=np.mean(np.abs(cal_centered-centered_profile[None,:,:]),axis=1)
            centered_global_mae=np.mean(np.abs(cal_centered),axis=1)
            # Fit thresholds for the day-aligned stability audit.
            f=fit.reshape(-1,n_channels); v=cal.reshape(-1,n_channels)
            q05,q50,q95=np.quantile(f,[.05,.50,.95],axis=0)
            q25,q75=np.quantile(f,[.25,.75],axis=0); iqr=q75-q25
            dfit=np.abs(np.diff(f,axis=0)); dcal=np.abs(np.diff(v,axis=0))
            dq99=np.quantile(dfit,.99,axis=0)
            out_frac=np.mean((v<q05)|(v>q95),axis=0)
            jump_frac=np.mean(dcal>dq99,axis=0)
            # Compare each held-out cycle with the fitted phase profile and a
            # no-phase global-median baseline. A ratio below 1 favors phase.
            for j in range(len(cal)):
                raw_ratios.append(np.divide(raw_phase_mae[j],raw_global_mae[j],out=np.full(n_channels,np.nan),where=raw_global_mae[j]>1e-12))
                centered_ratios.append(np.divide(centered_phase_mae[j],centered_global_mae[j],out=np.full(n_channels,np.nan),where=centered_global_mae[j]>1e-12))
            raw_ratios=np.stack(raw_ratios); centered_ratios=np.stack(centered_ratios)
            for ch in range(n_channels):
                rr=raw_ratios[:,ch]; cr=centered_ratios[:,ch]
                rmed=float(np.nanmedian(rr)) if np.any(np.isfinite(rr)) else None
                cmed=float(np.nanmedian(cr)) if np.any(np.isfinite(cr)) else None
                betterfrac=float(np.mean(rr[np.isfinite(rr)]<1)) if np.any(np.isfinite(rr)) else None
                # Correlation of held-out demeaned daily shape with fitted phase shape.
                ref=centered_profile[:,ch]
                for day in cal_centered:
                    aa=day[:,ch]; bb=ref
                    if np.std(aa)>1e-12 and np.std(bb)>1e-12:
                        corr_values.append(float(np.corrcoef(aa,bb)[0,1]))
                corr=float(np.median(corr_values)) if corr_values else None
                repeat_rows.append({
                    'entity':entity,'channel':ch,'candidate_period_ticks':period,
                    'fit_cycles':len(fit),'holdout_cycles':len(cal),'phase_radius_ticks':radius,
                    'holdout_raw_phase_mae_over_global_mae_median':rmed,
                    'holdout_cycles_phase_better_fraction':betterfrac,
                    'holdout_centered_shape_mae_over_zero_baseline_median':cmed,
                    'holdout_shape_profile_correlation_median':corr,
                })
                stability_rows.append({
                    'entity':entity,'channel':ch,'candidate_period_ticks':period,
                    'fit_cycles':len(fit),'holdout_cycles':len(cal),
                    'fit_q05':float(q05[ch]),'fit_median':float(q50[ch]),'fit_q95':float(q95[ch]),
                    'fit_iqr':float(iqr[ch]),'holdout_fraction_outside_fit_q05_q95':float(out_frac[ch]),
                    'fit_abs_step_q99':float(dq99[ch]),'holdout_fraction_steps_above_fit_q99':float(jump_frac[ch]),
                    'holdout_median_shift_over_fit_iqr':safe_ratio(abs(float(np.median(v[:,ch])-q50[ch])),float(iqr[ch])),
                })
            raw_channel_medians=column_nanmedian(raw_ratios)
            shape_channel_medians=column_nanmedian(centered_ratios)
            entity_period_rows.append({
                'entity':entity,'candidate_period_ticks':period,'fit_cycles':len(fit),'holdout_cycles':len(cal),
                'channels':n_channels,
                'median_raw_phase_error_ratio':float(np.nanmedian(raw_ratios)),
                'channels_raw_phase_ratio_below_1':int(np.sum(raw_channel_medians<1)),
                'median_centered_shape_error_ratio':float(np.nanmedian(centered_ratios)),
                'channels_centered_shape_ratio_below_1':int(np.sum(shape_channel_medians<1)),
                'median_holdout_range_outside_fraction':float(np.median(out_frac)),
                'median_holdout_step_q99_exceed_fraction':float(np.median(jump_frac)),
            })
        print(f'{entity}: rows={n}, channels={n_channels}',flush=True)
    def write_csv(name, rows):
        with (HERE/name).open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    write_csv('train_temporal_repeatability.csv',repeat_rows)
    write_csv('train_day_aligned_stability.csv',stability_rows)
    write_csv('train_temporal_entity_summary.csv',entity_period_rows)
    info={
        'data':'SMD train only; no test or labels read',
        'sampling':'1-minute samples per original OmniAnomaly paper; timestamps are absent from local arrays',
        'periods_ticks':list(PERIODS),
        'period_interpretation':'1440 ticks is a candidate daily period; 144, 288, 360, 480, 720 are exploratory sub-daily candidates, not assumed truths',
        'phase_origin':'relative to the first row in each train file; actual clock time cannot be recovered',
        'split':'complete cycles in temporal order; first ~70% of cycles fit, remaining cycles held out',
        'raw_phase_metric':'held-out MAE of phase-conditioned median divided by held-out MAE of one global fit median; <1 means phase profile predicts better',
        'shape_metric':'subtract each cycle median first, then compare phase-conditioned profile with zero baseline; tests repeated within-cycle shape apart from level shift',
        'radius':'about 1/96 of period on either side; minimum 1 tick',
        'stability':'held-out cycle values outside fit q05-q95 and absolute differences above fit q99; reported per channel and period',
        'caveats':['Period candidates are exploratory; no period is selected from holdout scores.',
                   'No timestamps means modulo phase is relative to file start, not wall-clock time.',
                   'Repeated shape is descriptive and does not imply a causal or operational cycle.']}
    (HERE/'train_temporal_method.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'period rows={len(repeat_rows)} stability rows={len(stability_rows)} entity-period rows={len(entity_period_rows)}')
    print('entity,period,fit/holdout_cycles,median_raw_ratio,channels_raw_better,median_shape_ratio,channels_shape_better,median_range_out,median_jump_exceed')
    for r in entity_period_rows:
        if r['candidate_period_ticks'] in (144,720,1440):
            print(f"{r['entity']},{r['candidate_period_ticks']},{r['fit_cycles']}/{r['holdout_cycles']},{r['median_raw_phase_error_ratio']:.3f},{r['channels_raw_phase_ratio_below_1']},{r['median_centered_shape_error_ratio']:.3f},{r['channels_centered_shape_ratio_below_1']},{r['median_holdout_range_outside_fraction']:.3f},{r['median_holdout_step_q99_exceed_fraction']:.3f}")

if __name__=='__main__': main()
