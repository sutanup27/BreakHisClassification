"""Independent raw-sample audit of M5 timing; no inference or model selection."""
import math
import random
import statistics
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))


def check_profile(profile,protocol):
    values=profile['samples_ms']
    if len(values)!=protocol['repeats'] or any(not math.isfinite(v) or v<=0 for v in values):raise ValueError('Invalid raw timings')
    expected=sorted(values)[math.ceil(.95*len(values))-1]
    if profile['median_ms']!=statistics.median(values) or profile['p95_ms']!=expected:raise ValueError('Saved timing summaries differ from raw samples')
    if profile['warmup']!=protocol['warmup'] or profile['batch_size']!=1 or profile['input_shape']!=[1,3,224,224]:raise ValueError('Timing protocol differs')


def main():
    from tools.run_m5 import OUT,read,save,verify_bindings,require,e,now
    plan=verify_bindings();require(4);p=plan['benchmarks'];summary=read('timing.json');files={};pids=set()
    for number in range(1,4):
        session=read(f'timing/session{number}.json');order=list(plan['models']);random.Random(p['order_seed']+number).shuffle(order)
        if session['order']!=[m['id'] for m in order]:raise ValueError('Model order was not prespecified random order')
        pids.add(session['hardware']['process_id'])
        for entry in plan['models']:
            name=f"timing/session{number}/{entry['id']}.json";r=read(name)
            if r['id']!=entry['id'] or r['checkpoint']!=entry['checkpoint']:raise ValueError('Timing model binding differs')
            for device in ('cpu','gpu'):
                check_profile(r['profiles'][device],p)
                end=r['end_to_end'][device];values=end['samples_total_ms'];n=end['images_per_repeat']
                if n!=4 or len(values)!=3 or any(not math.isfinite(v) or v<=0 for v in values):raise ValueError('Invalid end-to-end records')
                if end['median_ms_per_image']!=statistics.median(values)/n or end['throughput_images_per_second']!=1000*n/statistics.median(values):raise ValueError('End-to-end summary differs')
            memory=r['memory']
            if memory['cuda_peak_allocated_bytes']<memory['cuda_baseline_allocated_bytes'] or memory['cuda_peak_reserved_bytes']<memory['cuda_peak_allocated_bytes']:raise ValueError('Invalid memory scope/counts')
            files[name]=e.digest(OUT/name)
    if len(pids)!=3:raise ValueError('Sessions were not separate processes')
    for entry in plan['models']:
        for device in ('cpu','gpu'):
            values=[read(f"timing/session{n}/{entry['id']}.json")['profiles'][device]['median_ms'] for n in range(1,4)]
            saved=summary['models'][entry['id']][device]
            if saved['session_medians_ms']!=values or saved['median_of_session_medians_ms']!=statistics.median(values):raise ValueError('Aggregate timing differs')
    save('verification/raw_timing_audit.json',dict(status='verified',at=now(),verifier_sha256=e.digest(Path(__file__)),
        raw_profiles=len(plan['models'])*3*2,processes=3,summary_sha256=e.digest(OUT/'timing.json'),files=files))
    print('Independent raw timing audit passed: '+str(len(plan['models'])*3*2)+' CPU/GPU profiles')


if __name__=='__main__':main()
