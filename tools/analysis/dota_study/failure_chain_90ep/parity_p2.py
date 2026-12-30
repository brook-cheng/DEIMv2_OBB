import glob, json, sys, time
from pathlib import Path
import numpy as np

REPO = Path('/mnt/d/cx/thired/deimv2_daod')
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'tools/analysis/dota_study/smallobj_infer'))
import common as cm
import eval_patch as ep

OUT = REPO / 'out/dota_study/90ep_chain'
IMG_DIR = Path('/mnt/d/cx/thired/out/dota_study/90ep_chain/val_images')
GT_DIR = Path('/mnt/d/cx/thired/out/dota_study/90ep_chain/val_gt')
# use canonical local images/labels as in prior eval
IMG_DIR = Path('/mnt/d/cx/thired/out/yolo_teacher/dataset/small_cls6_16cls/val/images')
GT_DIR = Path('/mnt/d/cx/thired/small_cls6_handoff/val_1024_gt') if Path('/mnt/d/cx/thired/small_cls6_handoff/val_1024_gt').exists() else Path('/mnt/d/cx/thired/small_cls6_handoff/val_1024_labelTxt')
# prior eval used VAL_PATCH_GT likely /mnt/d/cx/thired/small_cls6_handoff/labels/val_1024/labelTxt
GT_DIR = Path('/mnt/d/cx/thired/small_cls6_handoff/labels/val_1024/labelTxt')
cm.REPO = REPO
cm.CLASSES_FILE = REPO / 'configs/custom_obb/dota15/classes.txt'
cm.VAL_IMG_DIR = IMG_DIR
cm.VAL_PATCH_GT = GT_DIR
ep.VAL_PATCH_GT = GT_DIR
ep.SIZE_BINS = [(0, 8), (8, 12), (12, 16), (16, 24), (24, 32), (32, 1e9)]
ep.SIZE_BIN_LABELS = ["<8", "[8,12)", "[12,16)", "[16,24)", "[24,32)", ">=32"]
classes = cm.load_classes()
print('images', len(list(IMG_DIR.glob('*.png'))), 'labels', len(list(GT_DIR.glob('*.txt'))), 'classes', len(classes), flush=True)

fs = sorted(glob.glob(str(OUT / 'shards/sz' if False else OUT / 'shards/sfz/last/*.npz')))
sh = [np.load(f) for f in fs]
# reconstruct per-patch predictions in global patch order
patches = [str(x) for x in np.load(OUT / 'gt_base.npz')['patches']]
allgp = np.concatenate([z['p_gpatch'] for z in sh]); allidx = np.concatenate([z['p_pred_idx'] for z in sh])
pcx = np.concatenate([z['p_cx'] for z in sh]); pcy = np.concatenate([z['p_cy'] for z in sh]); pw = np.concatenate([z['p_w'] for z in sh]); ph = np.concatenate([z['p_h'] for z in sh]); pth = np.concatenate([z['p_theta'] for z in sh])
pcls = np.concatenate([z['p_cls'] for z in sh]); pscore = np.concatenate([z['p_score'] for z in sh])
preds = []
for gp, stem in enumerate(patches):
    m = allgp == gp
    b = np.stack([pcx[m], pcy[m], pw[m], ph[m], pth[m]], axis=1)
    labs = pcls[m].astype(np.int64); sc = pscore[m]
    keep = sc > 0.01
    preds.append({'image': Path(stem).stem, 'labels': labs[keep].tolist(), 'boxes': b[keep].tolist(), 'scores': sc[keep].tolist()})
print('preds built', len(preds), 'total', sum(len(p['scores']) for p in preds), flush=True)
t0 = time.time()
strat = ep.eval_stratified(preds, classes, 0.01)
det_dir = OUT / 'parity_p2_sfz_last' / 'eval_txt'
det_dir.mkdir(parents=True, exist_ok=True)
overall = ep.eval_overall(preds, classes, 0.01, det_dir)
print('eval time', round(time.time()-t0, 1), flush=True)
ref = json.load(open(REPO / 'out/dota_study/q_supplement/ap_ap_cls6_90ep_sfz_last_sixbins.json'))
for k in ['AP50', 'AP75', 'mAP50_95']:
    rv = ref['overall'][k]; ov = overall.get(k, overall.get('mAP50_95') if k == 'mAP50_95' else None)
    if k == 'mAP50_95': rv = ref['overall'].get('mAP50_95', ref['overall'].get('mAP50_95'))
    print('overall', k, 'ref', rv, 'new', overall.get(k), 'diff', None if overall.get(k) is None else overall[k]-rv, flush=True)
print('overall keys', list(overall.keys()))
for lab in strat:
    rv = ref['by_size'].get(lab, {})
    print('bin', lab, 'ref mAP50', rv.get('mAP50'), 'new', strat[lab].get('mAP50'), 'diff', None if strat[lab].get('mAP50') is None else strat[lab].get('mAP50')-rv.get('mAP50', float('nan')), flush=True)
json.dump({'overall': overall, 'by_size': strat}, open(OUT / 'parity_p2_sfz_last' / 'result.json', 'w'), indent=1, default=float)
