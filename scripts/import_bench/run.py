"""run.py make --n N --dir D | run --dir D --shard K --of M --out F [--timeout S] | merge F... --out DIR
Every (tool, file) runs in a worker process per tool; a hang is killed at the timeout and the worker restarted; seconds are always recorded."""
import sys, os, json, time, argparse, multiprocessing as mp, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
EXT_OF = lambda f: f.rsplit('.', 1)[-1].lower()
def worker(tool, conn):
    try:
        import resource; resource.setrlimit(resource.RLIMIT_AS, (6 << 30, 6 << 30))
    except Exception: pass
    import tools; from common import Unsupported
    while True:
        p = conn.recv()
        if p is None: return
        t0 = time.perf_counter()
        try:
            o = tools.run(tool, p); conn.send(('ok', {k: v for k, v in o.items()}, time.perf_counter() - t0))
        except Unsupported as e: conn.send(('unsup', str(e), time.perf_counter() - t0))
        except MemoryError: conn.send(('oom', 'MemoryError', time.perf_counter() - t0))
        except BaseException as e: conn.send(('err', f'{type(e).__name__}: {str(e)[:200]}', time.perf_counter() - t0))
class W:
    def __init__(s, tool): s.tool = tool; s.start()
    def start(s):
        ctx = mp.get_context('spawn'); s.a, b = ctx.Pipe(); s.p = ctx.Process(target=worker, args=(s.tool, b), daemon=True); s.p.start()
    def call(s, path, timeout):
        t0 = time.perf_counter()
        try: s.a.send(path)
        except Exception: s.start(); s.a.send(path)
        if s.a.poll(timeout):
            try: return s.a.recv()
            except EOFError: s.p.join(1); s.start(); return ('crash', f'worker died (exit {s.p.exitcode})', time.perf_counter() - t0)
        s.p.kill(); s.p.join(); s.start(); return ('timeout', f'>{timeout}s', float(timeout))
    def close(s):
        try: s.a.send(None)
        except Exception: pass
        s.p.join(3); s.p.kill()
def cmd_run(a):
    import tools; from score import score_doc
    man = json.load(open(f'{a.dir}/manifest.json')); mine = [m for m in man if m['id'] % a.of == a.shard]; res = []
    for name in tools.REG:
        if not tools.available(name): continue
        ex = tools.REG[name]['exts']; fl = [m for m in mine if EXT_OF(m['file']) in ex]
        if not fl: continue
        w = W(name); ok = 0
        for m in fl:
            st, payload, secs = w.call(f"{a.dir}/{m['file']}", a.timeout)
            row = dict(id=m['id'], tool=name, kind=m['kind'], variant=m['variant'], split=m['split'], status=st, secs=round(secs, 3))
            if m['kind'] == 'hostile': row['survive'] = 0 if st in ('timeout', 'crash', 'oom') else 1
            else:
                out = payload if st == 'ok' else {'text': ''}
                try: r, uns = score_doc(out, m['truth']); row['m'] = {k: [v[0], v[1]] for k, v in r.items()}; row['uns'] = sorted(uns)
                except Exception as e: row['status'] = 'scorer-error'; row['err'] = repr(e)
                if st not in ('ok', 'unsup'): row['err'] = str(payload)[:200]
            res.append(row)
        w.close()
    json.dump(res, open(a.out, 'w'))
    print(f'shard {a.shard}: {len(res)} results')
def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest='c'); m = sp.add_parser('make'); m.add_argument('--n', type=int, default=800); m.add_argument('--dir', required=True)
    r = sp.add_parser('run'); r.add_argument('--dir', required=True); r.add_argument('--shard', type=int, required=True); r.add_argument('--of', type=int, default=20); r.add_argument('--out', required=True); r.add_argument('--timeout', type=float, default=90)
    g = sp.add_parser('merge'); g.add_argument('files', nargs='+'); g.add_argument('--dir', required=True); g.add_argument('--out', required=True); a = ap.parse_args()
    if a.c == 'make': import build_corpus; man = build_corpus.make(a.n, a.dir); print(len(man), 'files')
    elif a.c == 'run': cmd_run(a)
    else: import report; report.merge(a.files, a.dir, a.out)
if __name__ == '__main__': main()
