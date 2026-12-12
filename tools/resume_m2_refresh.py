"""Resume only the frozen updated-parent controls; never reselect or refit parents."""
import subprocess
import sys
import time

from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.refresh_baselines import (FollowupStudy, CONFIRM, CONTROLS, pipeline_status,
                                    session_start, rest, now, e, io, accounting, SessionBoundary)


def main():
    confirmed = ROOT/'artifacts/baselines'/CONFIRM
    models = e.read_json(confirmed/'development/retained_baselines.json')['models']
    parents = e.read_json(confirmed/'execution/ledger.json')['jobs']
    controller = confirmed/'execution/controller'
    with accounting.lease(controller):
        study = FollowupStudy('controls',models,parents)
        with accounting.lease(study.root):
            io.write_json(ROOT/'artifacts/baselines/active_study.json',dict(study_id=CONTROLS),root=ROOT)
            pipeline_status('rerunning_matched_controls',control_study=CONTROLS)
            session,deadline = session_start(study)
            failures = 0
            while True:
                try:
                    study.matrix(deadline)
                    session['status']='profiling_cuda';study.save();study.profiles()
                    session['status']='reviewing';study.save()
                    from tools.review_m2 import build
                    result=build(study.root)
                    if result['gpu_profile_status']!='Complete separate CUDA profiles':
                        raise ValueError('CUDA profile coverage is incomplete')
                    study.publish()
                    study.finish_documents()
                    session.update(status='complete',ended_at=now());study.save()
                    pipeline_status('complete',control_study=CONTROLS,
                        baseline_registry=str(confirmed/'development/retained_baselines.json'),
                        review=str(study.root/'development/m2_review_completion.json'))
                    print('M2 COMPLETE: '+str(study.root),flush=True)
                    return
                except SessionBoundary:
                    if (study.root/'execution/PAUSE').exists():raise InterruptedError('Paused by request')
                    session,deadline=rest(study,session)
                except subprocess.CalledProcessError as error:
                    # Reporting may briefly encounter Windows sharing locks. Every
                    # completed fit is verified and skipped on the next matrix pass.
                    if str(ROOT/'tools/build_results.py') not in error.cmd or failures>=3:
                        raise
                    failures+=1
                    print('Retrying report publication from saved results',flush=True)
                    time.sleep(2)


if __name__=='__main__':
    try:
        main()
    except BaseException as error:
        pipeline_status('failed',error_type=type(error).__name__,error=str(error))
        raise
