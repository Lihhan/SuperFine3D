"""Fault-injection test of camera_refine.py's CAMREF_LOCKSTEP mode (needs one GPU, no memory pressure): the batched
rasterization of the Powell starts (_ls_flush) raises torch.OutOfMemoryError from a chosen flush on, as when other jobs fill
the GPU (before the fix the waiting starts were never woken and the process hung). Every failing run must raise that error
out of camera_refine.py with no worker thread left (a watchdog dumps the stacks and fails the test instead of hanging); the usual caller fallback (rerun without CAMREF_LOCKSTEP / CAMREF_GRIDBATCH after a
CUDA allocation error) must then finish; lockstep back on in the same process must run normally. Every completed run must
write the cam_refined.json of the reference lockstep run, byte for byte. Cases: first / middle / last flush, and the first
flush issued by a start that has finished (_start_ls). Settings = the fast camera settings of bench/pipeline_body.py.
usage: bash setup/python.sh superfine3d/detail/whole/test_lockstep_oom.py INPUT_PNG MESH FIT_JSON OUT_DIR
       (OUT_DIR/<run>/cam_refined.json + OUT_DIR/test.json; TEST_TIMEOUT = seconds per run, default 900)"""
from os import environ as _E   # install locations, set by setup/env.sh (SF3D_ROOT, ...)
import os, sys, json, time, runpy, faulthandler, threading, filecmp
import torch, nvdiffrast.torch as dr, scipy.optimize as so
CR = os.environ.get('TEST_SCRIPT', f'{_E["SF3D_ROOT"]}/superfine3d/detail/whole/camera_refine.py')
LOCK = dict(CAMREF_THREADS='12', CAMREF_LOCKSTEP='1', CAMREF_HULL='1', CAMREF_LEAN='1', CAMREF_FNCACHE='1', CAMREF_MEMO='1',
            CAMREF_GRIDBATCH='72', CAMREF_FASTNORM='1')
TIMEOUT = float(os.environ.get('TEST_TIMEOUT', '900'))
INJ = dict(at=None, exit_only=False, n=0, nexit=0, fired=None, err=None)
_real = dr.rasterize
def _rasterize(*a, **k):   # counts the lockstep flushes; from the chosen one on, every one raises (memory stays full), before any allocation
    if sys._getframe(1).f_code.co_name == '_ls_flush':
        ex = sys._getframe(2).f_code.co_name == '_start_ls'; INJ['n'] += 1; INJ['nexit'] += ex
        if INJ['at'] is not None and (INJ['nexit'] if INJ['exit_only'] else INJ['n']) >= INJ['at'] and (ex or not INJ['exit_only']):
            if INJ['fired'] is None:
                INJ['fired'] = dict(flush=INJ['n'], exit_flush=ex, batch=int(a[1].shape[0]))
                INJ['err'] = torch.OutOfMemoryError('CUDA out of memory. Tried to allocate 1.00 GiB (injected by test_lockstep_oom.py)')
            else: INJ['fired']['later_flushes'] = INJ['fired'].get('later_flushes', 0) + 1   # stays 0 once the fix is in
            raise INJ['err']
    return _real(*a, **k)
dr.rasterize = _rasterize

def run(args, env, at=None, exit_only=False, linger=0.):
    """camera_refine.py in this process (runpy) under env, with the watchdog; returns (exception or None, seconds).
    linger > 0: each Powell start waits that long after it converges (timing only), so the others are all pending when it
    finishes and its _start_ls issues the flush (the path of the finished_start case)."""
    INJ.update(at=at, exit_only=exit_only, n=0, nexit=0, fired=None, err=None)
    old = sys.argv; sys.argv = [CR] + args; os.environ.update(env); t0 = time.time(); err = None; mini = so.minimize
    if linger > 0: so.minimize = lambda *a, **k: (mini(*a, **k), time.sleep(linger))[0]
    faulthandler.dump_traceback_later(TIMEOUT, exit=True)   # a hang prints every thread's stack and exits with status 1
    try: runpy.run_path(CR, run_name='__main__')
    except SystemExit: pass
    except BaseException as e: err = e
    finally:
        faulthandler.cancel_dump_traceback_later(); sys.argv = old; so.minimize = mini
        for k in env: os.environ.pop(k, None)
    return err, time.time() - t0

def refine_with_fallback(args, inject):
    """what a driver does: lockstep first; after a CUDA allocation error rerun without lockstep and grid batching.
    returns (first run's error, its seconds, injection record, error is the injected object, fallback env, fallback seconds)."""
    err, t1 = run(args, LOCK, **inject); fired, same = INJ['fired'], err is not None and err is INJ['err']
    if err is None: return None, t1, fired, False, None, 0.
    if not (isinstance(err, RuntimeError) and ('cudaMalloc' in str(err) or 'out of memory' in str(err))): raise err
    torch.cuda.empty_cache(); env = {k: v for k, v in LOCK.items() if k not in ('CAMREF_LOCKSTEP', 'CAMREF_GRIDBATCH')}
    err2, t2 = run(args, env)
    if err2 is not None: raise err2
    return err, t1, fired, same, env, t2

if __name__ == '__main__':
    INP, MESH, FJ, OUT = sys.argv[1:5]; os.makedirs(OUT, exist_ok=True)
    A = lambda n: (os.makedirs(f'{OUT}/{n}', exist_ok=True), [INP, MESH, FJ, f'{OUT}/{n}/cam_refined.json'])[1]
    nthr = threading.active_count(); rep = dict(script=CR, cases={}); ok = True
    err, t = run(A('ref'), LOCK); assert err is None, err
    nflush, nexit = INJ['n'], INJ['nexit']; rep['ref'] = dict(seconds=round(t, 1), flushes=nflush, exit_flushes=nexit)
    print(f'reference lockstep run: {t:.1f} s, {nflush} flushes ({nexit} by finished starts)', flush=True)
    cases = dict(first=dict(at=1), middle=dict(at=max(1, nflush // 2)), last=dict(at=nflush), finished_start=dict(at=1, exit_only=True, linger=.3))
    for name, inj in cases.items():
        if os.path.exists(f'{OUT}/{name}/cam_refined.json'): os.remove(f'{OUT}/{name}/cam_refined.json')
        err, t1, fired, same, env, t2 = refine_with_fallback(A(name), inj)
        r = dict(inject=inj, fired=fired, raised=type(err).__name__ if err is not None else None, raised_injected_object=same,
                 seconds_to_raise=round(t1, 1), fallback_env=sorted(env) if env else None, fallback_seconds=round(t2, 1),
                 threads_left=threading.active_count() - nthr, same_json=filecmp.cmp(f'{OUT}/{name}/cam_refined.json', f'{OUT}/ref/cam_refined.json', shallow=False))
        r['pass'] = bool(fired and same and r['raised'] == 'OutOfMemoryError' and r['threads_left'] == 0 and r['same_json'])
        rep['cases'][name] = r; ok &= r['pass']; print(name, json.dumps(r), flush=True)
    err, t = run(A('relock'), LOCK)   # lockstep again in the same process: nothing left over from the failures
    r = dict(raised=type(err).__name__ if err is not None else None, seconds=round(t, 1),
             same_json=err is None and filecmp.cmp(f'{OUT}/relock/cam_refined.json', f'{OUT}/ref/cam_refined.json', shallow=False))
    r['pass'] = r['raised'] is None and r['same_json']; rep['relock'] = r; ok &= r['pass']; print('relock', json.dumps(r), flush=True)
    rep['pass'] = bool(ok); json.dump(rep, open(f'{OUT}/test.json', 'w'), indent=1)
    print('PASS' if ok else 'FAIL', flush=True); sys.exit(0 if ok else 1)
