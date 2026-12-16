"""Online AppWorld streams with an explicit paid-model opt-in."""
import argparse
import fcntl
import math
import os
from pathlib import Path
import signal
import sys
import time

HERE = Path(__file__).resolve().parent


def arguments():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('--tasks', type=Path, default=HERE.parent/'configs/stream.csv')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--steps', type=int, default=40, help='Prefix length per application (1–40)')
    p.add_argument('--workers', type=int, default=4, help='Simultaneous isolated processes per task (1–7)')
    p.add_argument('--same-graph', action='store_true', help='Add the zero-policy control on the first ten per app')
    p.add_argument('--prepare-only', action='store_true', help='Check dataset, bootstrap graphs, then stop')
    p.add_argument('--allow-paid', action='store_true', help='Send AppWorld turns to DeepSeek')
    p.add_argument('--max-usd', type=float, help='Estimated spending limit for the whole run')
    a = p.parse_args()
    if not __debug__:
        p.error('Run without -O so all invariants are checked')
    if not (1 <= a.steps <= 40 and 1 <= a.workers <= 7):
        p.error('Invalid steps or workers')
    if a.allow_paid and not (a.max_usd and math.isfinite(a.max_usd) and a.max_usd > 0 and os.environ.get('DEEPSEEK_API_KEY')):
        p.error('--allow-paid requires DEEPSEEK_API_KEY and a finite positive --max-usd')
    if not os.environ.get('APPWORLD_ROOT'):
        p.error('Set APPWORLD_ROOT to an installed AppWorld checkout with data and experiments')
    world = Path(os.environ['APPWORLD_ROOT']).resolve()
    for resource in ['data/tasks', 'data/api_docs/standard','experiments/code/recoma',
                     'experiments/prompts/react.txt', 'experiments/configs/react_gpt4o_test_normal.jsonnet']:
        if not (world/resource).exists():
            p.error(f'Missing AppWorld resource {resource}')
    a.output = a.output.resolve()
    if a.output.is_relative_to(HERE.parent):
        p.error('Choose an output location outside the repository for private traces')
    if not a.allow_paid:
        os.environ.pop('DEEPSEEK_API_KEY',None)
    os.environ.update(D103_OUT=str(a.output), D103_STUB_LLM='0' if a.allow_paid else '1',
                      APPWORLD_ROOT=str(world), JOINT_REWARD='whole_task_tokens_v1',
                      PYTHONHASHSEED='0', MPLCONFIGDIR=str(a.output/'.mpl'))
    return a


def run_jobs(s, jobs, workers):
    active = {}
    remaining = []
    for job in jobs:
        name = job['episode_id']
        done = s.OUT/'episodes'/name/'summary.json'
        if done.exists():
            if s.read(s.OUT/'jobs'/(name+'.json')) != job:
                raise ValueError(f'Job changed for {name}')
            s.validate(s.read(done), job)
        else:
            remaining.append(job)
    while remaining or active:
        if (s.OUT/'PAUSE').exists():
            raise SystemExit('Paused. Remove PAUSE before resuming.')
        while remaining and len(active) < workers:
            job = remaining.pop(0)
            proc = s.runner.spawn_arm(job)
            active[proc.pid] = (proc, job)
        for pid, (proc, job) in list(active.items()):
            if proc.poll() is None:
                continue
            s.runner._LOG_HANDLES.pop(pid).close()
            s.runner.RUNNING.pop(pid)
            del active[pid]
            if proc.returncode:
                raise RuntimeError(f"Check private log at {s.OUT}/logs/{job['episode_id']}.log")
            s.validate(s.read(s.OUT/'episodes'/job['episode_id']/'summary.json'), job)
        time.sleep(.12)


def execute(a, s, inputs):
    rows = inputs.resolve(a.tasks)
    path = s.OUT/'manifest.json'
    fingerprint = {str(p.relative_to(HERE)):s.sha_file(p) for p in HERE.rglob('*.py')}
    config = dict(offline=not a.allow_paid, stream=s.sha_file(a.tasks), source=fingerprint,
                  model='deepseek-flash', temperature=0, root=os.environ['APPWORLD_ROOT'],
                  estimate=dict(caps=dict(calls=160*8*80, prompt_tokens_stop=10**10,
                                          completion_tokens_stop=10**8, usd_stop=a.max_usd if a.allow_paid else 0)))
    if not path.exists():
        if any(p.name!='active.lock' for p in s.OUT.iterdir()):
            raise RuntimeError('Choose an empty output directory')
        files = inputs.build(rows)
        s.write_json(path,dict(**config, rows=rows, files=files, registered_at=s.runner.now()))
    m = s.read(path)
    if any(m[k]!=v for k,v in config.items()) or rows!=m['rows']:
        raise RuntimeError('Changed run inputs. Choose a fresh output directory.')
    for rel,h in m['files'].items():
        if s.sha_file(s.OUT/rel)!=h:
            raise RuntimeError('Changed run asset '+rel)
    print(s.TAG, len(rows), 'tasks registered', flush=True)
    if a.prepare_only:
        return
    state = {cat:s.initial() for cat in s.ORDER}
    for item in rows[:4*a.steps]:
        c,t = item['category'], item['task_id']
        dest = s.plan.task_record_path(c,t)
        if dest.exists():
            row = s.read(dest)
            assert row['before'] == state[c]
            state[c] = row['after']
            assert s.sha_file(s.OUT/c/'snapshots'/t/'committed.json')==row['graph_after']
        else:
            # A crash can land between the atomic graph replacement and task commit.
            snap = s.OUT/c/'snapshots'/t
            if (snap/'committed.json').is_file() and (snap/'graph_state.json').is_file():
                s.graph_store.save_graph(s.read(snap/'graph_state.json'),s.plan.graph_path(c))
            jobs = s.prepare(item,state[c])
            run_jobs(s,list(jobs.values()),a.workers)
            state[c] = s.finish(item,state[c],jobs)
        if a.same_graph and item['order']<=40:
            j = s.read(s.OUT/'jobs'/(s.plan.episode_id(c,t,'R')+'.json'))
            assert s.sha_file(Path(j['graph_path']))==s.read(dest)['graph_before']
            control = dict(j,theta=s.initial()['nav'],weights_path=str(s.OUT/c/'static/nav.json'),
                           bank=[],train=False,episode_id=f'zero4_{c.lower()}_{t}')
            run_jobs(s,[control],1)
            score=s.validate(s.read(s.OUT/'episodes'/control['episode_id']/'summary.json'),control)
            s.write_json(s.OUT/'results'/(t+'.json'),score)


def main():
    a = arguments()
    os.umask(0o077)
    a.output.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(HERE/'engine'))
    import stream as s
    import inputs
    with (a.output/'active.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
            signal.signal(sig,s.runner.terminate_running)
        try:
            execute(a,s,inputs)
        finally:
            s.runner.terminate_running()


if __name__ == '__main__':
    main()
