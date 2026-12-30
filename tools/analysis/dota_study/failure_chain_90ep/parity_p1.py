import gc, json, sys, time
from pathlib import Path
import numpy as np, torch

REPO = Path('/mnt/d/cx/thired/deimv2_daod')
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'tools/analysis/dota_study/smallobj_infer'))
sys.path.insert(0, str(REPO / 'tools/analysis/dota_study/failure_chain_90ep'))
import common as cm
from shadow_forward import load_shadow

OUT = REPO / 'out/dota_study/90ep_chain'
IMG_DIR = Path('/mnt/d/cx/thired/out/dota_study/90ep_chain/val_images')
IMG_DIR = Path('/mnt/d/cx/thired/out/yolo_teacher/dataset/small_cls6_16cls/val/images')
cm.REPO = REPO
cm.CLASSES_FILE = REPO / 'configs/custom_obb/dota15/classes.txt'
cm.VAL_IMG_DIR = IMG_DIR

reg = json.load(open(REPO / 'tools/analysis/dota_study/failure_chain_90ep/registry_90ep.json'))
base = np.load(OUT / 'gt_base.npz')
patches = [str(x) for x in base['patches']]
gb = base['g_bin6']; off = base['gt_offsets']
# pick 16 patches covering 6 bins
first = {}
for gp in range(len(patches)):
    lo, hi = int(off[gp]), int(off[gp+1])
    for b in (gb[lo:hi] if hi > lo else []):
        first.setdefault(int(b), gp)
sel = []
for b in range(6):
    if b in first: sel.append(first[b])
for gp in range(len(patches)):
    if len(sel) >= 16: break
    if gp not in sel and off[gp+1] > off[gp]: sel.append(gp)
print('P1 patches', len(sel), 'bins covered', sorted(first), flush=True)
paths = [IMG_DIR / (patches[gp] + '.png') for gp in sel]

def run_shadow(item, tag, files):
    sm = load_shadow(item, tag, device='cuda:0')
    with torch.inference_mode():
        res = [cm.preprocess_path(str(p), sm.size_hw) for p in files]
        x = torch.stack([r[0] for r in res]); sizes = torch.tensor([r[1] for r in res], dtype=torch.float32, device='cuda:0')
        labels, boxes, scores, tr = sm.forward_batch(x, sizes)
    out = {'labels': labels.numpy().copy(), 'boxes': boxes.numpy().copy(), 'scores': scores.numpy().copy(),
           'raw_boxes': tr['official_boxes'].detach().cpu().numpy().copy(), 'raw_logits': tr['official_labels'].detach().cpu().numpy().copy()}
    del sm, x, res
    gc.collect(); torch.cuda.empty_cache()
    return out

def run_plain(item, tag, files):
    cfg = Path(item['config']); ck = Path(item['weights'][tag])
    model, post, size_hw, meta = cm.load_deploy_model('cuda:0', REPO / cfg, REPO / ck)
    with torch.inference_mode():
        res = [cm.preprocess_path(str(p), size_hw) for p in files]
        x = torch.stack([r[0] for r in res]); sizes = torch.tensor([r[1] for r in res], dtype=torch.float32, device='cuda:0')
        outputs = model(x.to('cuda:0'))
        lab, box, sc = post(outputs, sizes)
    out = {'labels': lab.cpu().numpy().copy(), 'boxes': box.cpu().numpy().copy(), 'scores': sc.cpu().numpy().copy(),
           'raw_boxes': outputs['pred_boxes'].detach().cpu().numpy().copy(), 'raw_logits': outputs['pred_logits'].detach().cpu().numpy().copy()}
    del model, post, x, res
    gc.collect(); torch.cuda.empty_cache()
    return out

rows = []
for mname, item in reg['models'].items():
    if mname == 'yolo11x_obb': continue
    for tag in ['last', 'best2']:
        t0 = time.time()
        try:
            a = run_shadow(item, tag, paths)
            b = run_plain(item, tag, paths)
            d = {}
            for k in ['raw_boxes', 'raw_logits', 'boxes', 'scores']:
                d[k] = float(np.max(np.abs(a[k].astype(np.float64) - b[k].astype(np.float64))))
            d['labels_equal'] = bool(np.array_equal(a['labels'], b['labels']))
            ok = d['labels_equal'] and all(d[k] <= 1e-4 for k in ['raw_boxes', 'raw_logits', 'boxes', 'scores'])
            rows.append({'model': mname, 'ckpt': tag, 'ok': ok, 'diff': d, 'seconds': round(time.time()-t0, 1)})
            print('P1', mname, tag, 'OK' if ok else 'FAIL', d, flush=True)
            del a, b; gc.collect(); torch.cuda.empty_cache()
        except Exception as e:
            rows.append({'model': mname, 'ckpt': tag, 'ok': False, 'error': repr(e)})
            print('P1', mname, tag, 'ERROR', repr(e), flush=True)
json.dump(rows, open(OUT / 'parity_p1.json', 'w'), indent=1)
print('P1_ALL_OK', all(r['ok'] for r in rows) and len(rows) == 12)
