"""Continue bounded eight-hour model-recipe sessions with an explicit rest interval."""
import argparse
from datetime import datetime,timezone,timedelta
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import tempfile
ROOT=Path(__file__).resolve().parents[1]


def read(p):return json.loads(p.read_text(encoding='utf-8'))
def save(p,value):
    p.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=p.parent,prefix=p.name+'.',suffix='.tmp',delete=False) as stream:
        temporary=Path(stream.name);json.dump(value,stream,indent=2,allow_nan=False)
    temporary.replace(p)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--policy',type=Path,required=True);p.add_argument('--rest-hours',type=float,default=1);p.add_argument('--max-sessions',type=int,default=6);args=p.parse_args()
    policy=read(args.policy);root=ROOT/'artifacts/baselines'/policy['study_id'];status_file=root/'execution/campaign_status.json'
    if args.rest_hours<1 or args.max_sessions<1 or args.max_sessions*policy['session_hours']>policy['total_wall_hours']:raise ValueError('Rest >=1h and session count within registered total allocation required')
    # Separate lock: the active model worker owns the fitting-study lease.
    lock=root/'execution/campaign.lock';lock.parent.mkdir(parents=True,exist_ok=True)
    with lock.open('a+b') as stream:
        stream.write(b'0');stream.flush();stream.seek(0)
        if sys.platform=='win32':
            import msvcrt
            msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        status=dict(pid=os.getpid(),status='monitoring_current_session',rest_hours=args.rest_hours,max_sessions=args.max_sessions,policy_sha256=__import__('hashlib').sha256(args.policy.read_bytes()).hexdigest())
        def update(**fields):status.update(fields,updated_at=datetime.now(timezone.utc).isoformat());save(status_file,status)
        update()
        while True:
            if (root/'execution/PAUSE').exists():update(status='paused_by_request');return
            live=read(root/'execution/live_status.json');ledger=read(root/'execution/ledger.json');sessions=ledger['sessions'];last=sessions[-1]
            if live['status']=='execution_complete':
                update(status='auditing_completion')
                log=root/'development/completion-audit.log';log.parent.mkdir(parents=True,exist_ok=True)
                with log.open('w',encoding='utf-8') as out:result=subprocess.run([sys.executable,str(ROOT/'tools/audit_recipe_cohort.py'),'--study-directory',str(root),'--update-tracker'],cwd=ROOT,stdout=out,stderr=subprocess.STDOUT)
                if result.returncode:update(status='completion_audit_failed');return
                update(status='execution_complete_quality_review_pending',completion=str(root/'development/completion.json'));return
            if live['status'] in ('failed','interrupted'):
                update(status='needs_attention',error=last.get('error'));return
            if live['status']=='paused_session_boundary':
                if len(sessions)>=args.max_sessions:update(status='session_allocation_exhausted');return
                end=datetime.fromisoformat(last['ended_at']);resume_at=end+timedelta(hours=args.rest_hours)
                update(status='resting',resume_at=resume_at.isoformat(),completed_sessions=len(sessions))
                while datetime.now(timezone.utc)<resume_at:
                    if (root/'execution/PAUSE').exists():update(status='paused_by_request');return
                    time.sleep(min(30,max(1,(resume_at-datetime.now(timezone.utc)).total_seconds())))
                update(status='starting_next_session')
                number=len(sessions)+1;out=root/'execution'/('session-'+str(number)+'.log');err=out.with_suffix('.error.log')
                with out.open('a',encoding='utf-8') as stdout,err.open('a',encoding='utf-8') as stderr:
                    child=subprocess.Popen([sys.executable,str(ROOT/'tools/model_recipe_study.py'),'--policy',str(args.policy.resolve())],cwd=ROOT,stdout=stdout,stderr=stderr)
                    update(status='running_session',child_pid=child.pid,session_number=number)
                    while child.poll() is None:
                        time.sleep(15)
                    if child.returncode:update(status='needs_attention',error='Worker exited '+str(child.returncode));return
            else:
                update(status='monitoring_current_session',phase=live['status'],completed_sessions=len(sessions)-1,active_jobs=live.get('active_jobs',[]));time.sleep(15)


if __name__=='__main__':main()
