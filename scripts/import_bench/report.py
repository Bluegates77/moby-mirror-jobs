import json, collections, statistics, os
import tools
METRICS_BY_KIND = None
def pct(n, d): return 100.0 * n / d if d else None
def merge(files, dirp, out):
    rows = [r for f in files for r in json.load(open(f))]; man = {m['id']: m for m in json.load(open(f'{dirp}/manifest.json'))}; os.makedirs(out, exist_ok=True)
    json.dump(rows, open(f'{out}/rows.json', 'w')); L = []
    kinds = sorted({r['kind'] for r in rows if r['kind'] != 'hostile'}); toolnames = sorted({r['tool'] for r in rows})
    def agg(sel):
        a = collections.defaultdict(lambda: [0.0, 0.0])
        for r in sel:
            for k, (n, d) in (r.get('m') or {}).items(): a[k][0] += n; a[k][1] += d
        return {k: pct(*v) for k, v in a.items() if v[1]}
    # per kind: which tools are eligible (handle the extension) and score = mean of its metrics (each metric equal weight)
    table = {}; secs = {}
    for t in toolnames:
        for split in ('test', 'dev'):
            for k in kinds:
                sel = [r for r in rows if r['tool'] == t and r['kind'] == k and r['split'] == split and 'm' in r]
                if sel: ag = agg(sel); table[(t, k, split)] = (sum(ag.values()) / len(ag), ag, len(sel))
        s = [r['secs'] for r in rows if r['tool'] == t]; secs[t] = (statistics.median(s), sum(s), len(s))
    L.append('# Import bake-off\n'); L.append(f'{len(rows)} results, {len(man)} files, tools: {len(toolnames)}. Headline = TEST split (dev was for fixing adapters). Time is a tie-breaker only.\n')
    for split in ('test', 'dev'):
        L.append(f'\n## Score by kind ({split}); a kind a tool cannot read counts 0 in "overall"\n'); L.append('| tool | licence | ' + ' | '.join(kinds) + ' | overall | median s/file | total s |'); L.append('|' + '---|' * (len(kinds) + 5))
        lic = {t: tools.licence(t) if t in tools.REG else ('', '') for t in toolnames}; ov = {}
        for t in toolnames:
            vals = [table[(t, k, split)][0] if (t, k, split) in table else 0.0 for k in kinds]; ov[t] = sum(vals) / len(kinds)
        for t in sorted(toolnames, key=lambda t: (-round(ov[t], 1), secs[t][0])):
            cells = [f"{table[(t,k,split)][0]:.1f}" if (t, k, split) in table else '–' for k in kinds]; bo = ' (benchmark only)' if t in tools.REG and tools.REG[t]['bo'] else ''
            L.append(f"| {t} | {lic[t][0]}{bo} {lic[t][1]} | " + ' | '.join(cells) + f" | **{ov[t]:.1f}** | {secs[t][0]:.2f} | {secs[t][1]:.0f} |")
    # per kind winner and per-metric best and what the complement would give
    L.append('\n## Per kind: best tool, and which metrics another tool does better (the complement list)\n')
    for k in kinds:
        cand = {t: table[(t, k, 'test')] for t in toolnames if (t, k, 'test') in table}
        if not cand: continue
        best = max(cand, key=lambda t: (round(cand[t][0], 2), -secs[t][0])); L.append(f'\n### {k}: best = **{best}** {cand[best][0]:.1f}')
        ms = sorted({m for t in cand for m in cand[t][1]}); comp = []
        for m in ms:
            b = cand[best][1].get(m, 0.0); w = max(cand, key=lambda t: cand[t][1].get(m, -1)); wv = cand[w][1].get(m, 0.0)
            if wv > b + .05: comp.append(f'{m}: {w} {wv:.1f} (best tool {b:.1f})')
        top = {m: max(cand[t][1].get(m, 0.0) for t in cand) for m in ms}; L.append(f'- best alone {cand[best][0]:.1f}; best-of-all-tools per metric {sum(top.values())/len(top):.1f}')
        L.append('- complement: ' + ('; '.join(comp) if comp else 'none, the best tool leads every metric'))
        L.append('\n| tool | ' + ' | '.join(ms) + ' | n files |'); L.append('|' + '---|' * (len(ms) + 2))
        for t in sorted(cand, key=lambda t: -cand[t][0]): L.append(f'| {t} | ' + ' | '.join(f"{cand[t][1][m]:.1f}" if m in cand[t][1] else '–' for m in ms) + f' | {cand[t][2]} |')
        # worst variants for the best tool
        byv = collections.defaultdict(list)
        for r in rows:
            if r['tool'] == best and r['kind'] == k and r['split'] == 'test' and 'm' in r: byv[r['variant']].append(r)
        wv = sorted(((sum(agg(v).values()) / max(1, len(agg(v))), n) for n, v in byv.items()))[:6]
        L.append('- weakest variants for the best tool: ' + ', '.join(f'{n} {s:.0f}' for s, n in wv))
    L.append('\n## Hostile files (survive = finished inside the limit, process alive; a clean error counts as surviving)\n'); L.append('| tool | survived | hung | crashed | out of memory | clean errors |'); L.append('|---|---|---|---|---|---|')
    for t in toolnames:
        h = [r for r in rows if r['tool'] == t and r['kind'] == 'hostile']
        if h: L.append(f"| {t} | {sum(r['survive'] for r in h)}/{len(h)} | {sum(r['status']=='timeout' for r in h)} | {sum(r['status']=='crash' for r in h)} | {sum(r['status']=='oom' for r in h)} | {sum(r['status']=='err' for r in h)} |")
    L.append('\n## Failures and unsupported (non-hostile): counts per tool\n'); L.append('| tool | ok | error | timeout | crash | unsupported | scorer-error |'); L.append('|---|---|---|---|---|---|---|')
    for t in toolnames:
        c = collections.Counter(r['status'] for r in rows if r['tool'] == t and r['kind'] != 'hostile'); L.append(f"| {t} | {c['ok']} | {c['err']} | {c['timeout']} | {c['crash']+c['oom']} | {c['unsup']} | {c['scorer-error']} |")
    errs = collections.Counter((r['tool'], r.get('err', '')[:90]) for r in rows if r.get('status') in ('err', 'scorer-error') and r['kind'] != 'hostile')
    L.append('\n## Most common errors\n'); L += [f'- {t}: {e} ×{n}' for (t, e), n in errs.most_common(15)]
    open(f'{out}/report.md', 'w').write('\n'.join(L)); print('\n'.join(L)[:200000])
