"""Delete the X-ray data no medical professional labelled or checked (owner's order, 2026-12-24).
The list is fixed here, not taken from the run form. Only lists unless YES=1.
Refuses to do anything if the radiologist-marked NIH copy, which replaces the full NIH set, is not there."""
import os
from huggingface_hub import HfApi

R = 'Middle-child/moby-public-assets'
FOLDERS = ['datasets/nih-chestxray14',            # labels read from reports by a computer
           'datasets/openi-xray',                 # paper figures, sorted by script
           'datasets/commons-xray',               # uploads nobody checked
           'datasets/spondylolisthesis-landmarks',  # no checker named
           'datasets/knee-osteoporosis']          # no checker named; labels from a bone density scan
FILES = ['datasets/medmnist-v3/chestmnist%s.npz' % s for s in ('', '_64', '_128', '_224')]  # the same computer-read NIH labels

api = HfApi()
yes = os.environ.get('YES') == '1'


def files(folder):
    return [f for f in api.list_repo_tree(R, path_in_repo=folder, repo_type='dataset', recursive=True) if hasattr(f, 'size')]


box = {f.path: f.size for f in files('datasets/nih-radiologist-boxes')}
if box.get('datasets/nih-radiologist-boxes/nih-radiologist-boxes.zip', 0) < 300e6:
    raise SystemExit('the radiologist-marked copy is not there; nothing removed')
present = {f.path for f in api.list_repo_tree(R, path_in_repo='datasets', repo_type='dataset')}
total = 0.0
for d in FOLDERS:
    if d not in present:
        print('already gone', d)
        continue
    fs = files(d)
    gb = sum(f.size for f in fs) / 1e9
    total += gb
    print('%s %s: %d files, %.3f GB' % ('DELETE' if yes else 'would delete', d, len(fs), gb), flush=True)
    if yes:
        api.delete_folder(d, repo_id=R, repo_type='dataset', commit_message='Remove %s: not checked by a medical professional' % d)
have = {f.path: f.size for f in files('datasets/medmnist-v3')}
gone = [p for p in FILES if p in have]
gb = sum(have[p] for p in gone) / 1e9
total += gb
print('%s %d chest files of medmnist-v3, %.3f GB: %s' % ('DELETE' if yes else 'would delete', len(gone), gb, gone), flush=True)
if yes and gone:
    api.delete_files(R, gone, repo_type='dataset', commit_message='Remove the MedMNIST chest set: computer-read labels')
print('total %.3f GB' % total)
