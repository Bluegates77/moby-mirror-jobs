"""Stage 1: the DOI of every article in our SBU-BBL Elsevier copy (taken from the file names: <hash>_<title>_<doi with / as _>.xml). Writes reports/sbu_licence/dois.txt.gz (one DOI per line, with the original '/' restored where the prefix ends)."""
import os, re, gzip, time, random
import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem
R = 'Middle-child/moby-public-assets'; D = 'datasets/elsevier-third-party/SBU-BBL_Elsevier-OpenAccess/data'; a = HfApi(); fs = HfFileSystem()
files = sorted(f.path for f in a.list_repo_tree(R, path_in_repo=D, repo_type='dataset') if f.path.endswith('.parquet')); n = 0; seen = set()
for p in files:
    for t in range(10):
        try: names = pq.read_table(fs.open('datasets/' + R + '/' + p, 'rb'), columns=['filename']).column('filename').to_pylist(); break
        except Exception: time.sleep(min(300, 10 * 2 ** t) + random.random() * 10)
    for f in names:
        m = re.search(r'_(10\.\d{4,9})_(.+)\.xml$', f or '')
        if m: seen.add((m.group(1) + '/' + m.group(2)).lower())
print('DOIs', len(seen), 'from', len(files), 'files', flush=True)
with gzip.open('/tmp/dois.txt.gz', 'wt') as o: o.write('\n'.join(sorted(seen)) + '\n')
a.upload_file(path_or_fileobj='/tmp/dois.txt.gz', path_in_repo='reports/sbu_licence/dois.txt.gz', repo_id=R, repo_type='dataset', commit_message='SBU-BBL DOIs for the Crossref licence check')
