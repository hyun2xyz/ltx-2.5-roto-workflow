"""Veil removal (DEVAIL_V3): a new producer derived from a finished refined producer.

ViTMatte can leave partial coverage over background that shows clearly between strands (blue sky between
dark curls, blown-out sky beside blonde hair). Over a new plate that coverage reads as a grey or white veil.

Per pixel this estimates a local foreground colour (normalized convolution of the refined F where A is
near-opaque) and a local background colour (normalized convolution of the source RGB where A is ~0),
projects the source colour onto that pair, and LOWERS A toward that projection only where
  1) the pair is distinguishable (colour separation),
  2) the source colour lies on the line between them (small residual),
  3) A is below the near-opaque band, and
  4) the nearby background is smooth (sky), so its colour behind the subject can be estimated at all;
     over textured backgrounds (sea foam, foliage, buildings) nothing is changed.
Where the colours are NOT distinguishable because the background is blown out (backlit blonde hair or a
sun flare against white sky), colour cannot decide and ViTMatte tends to leave a per-frame white blob that
comes and goes between frames. There, and only over a bright smooth background, A is lowered toward the
LTX raw prior (temporally coherent video model) where A exceeds it; where the prior agrees nothing changes.
The correction weight is smoothed spatially (not A itself) so pixel noise cannot punch holes.
It never raises A, and applies no erosion, threshold, blur or feather to A. F is then re-estimated with
the refiner's ML parameters from the new A. The refined producer (and its A/F) is preserved untouched;
the new producer keeps references to it.
"""
from pathlib import Path
import json, time

from .common import REPO, command, read_json, save_json, sha
from .media import pixel_sha, require_f32

METHOD = 'DEVAIL_V3_COLOUR_EVIDENCE_OR_LTX_PRIOR_WHERE_BLOWN_OUT_LOWER_ONLY'
PARAMS = dict(fg_lo=.85, fg_hi=.98, bg_max=.01, sep_lo=.08, sep_hi=.18, res_lo=.04, res_hi=.10,
              keep_lo=.85, keep_hi=.95, tex_lo=.012, tex_hi=.020, bright_lo=.80, bright_hi=.90,
              conf_sigma=3, scale=4, sigmas=[8, 32])


def _smooth(e0, e1, x):
    import numpy as np
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def _nconv(image, weight, scale, sigmas):
    """Normalized convolution at 1/scale. Scales are blended smoothly by support (no hard switching,
    which would print blocks into the estimate): a narrow estimate is trusted where it has support,
    otherwise the next wider one shows through; the widest falls back to the global mean."""
    import numpy as np
    import cv2
    h, w = weight.shape
    size = (w // scale, h // scale)
    ws = cv2.resize(weight, size, interpolation=cv2.INTER_AREA)
    xs = cv2.resize(image * weight[..., None], size, interpolation=cv2.INTER_AREA)
    mean = xs.reshape(-1, 3).sum(0) / max(float(ws.sum()), 1e-6)
    out = np.broadcast_to(mean.astype(np.float32), xs.shape).copy()
    for sigma in reversed(sigmas):  # widest first, narrower estimates layered on top
        num = cv2.GaussianBlur(xs, (0, 0), sigma)
        den = cv2.GaussianBlur(ws, (0, 0), sigma)
        est = num / np.maximum(den, 1e-6)[..., None]
        trust = np.clip(den / .05, 0, 1)[..., None]
        out = trust * est + (1 - trust) * out
    return cv2.resize(out.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)


def devail_alpha(rgb, alpha, foreground, params=PARAMS, prior=None):
    """rgb/foreground: HxWx3 float32 code values 0..1; alpha/prior: HxW float32. Returns (new alpha, stats).
    Without a prior only the colour-evidence branch runs."""
    import numpy as np
    import cv2
    p = params
    w_fg = _smooth(p['fg_lo'], p['fg_hi'], alpha).astype(np.float32)
    w_bg = (alpha <= p['bg_max']).astype(np.float32)
    f_ref = _nconv(foreground, w_fg, p['scale'], p['sigmas'])
    b_ref = _nconv(rgb, w_bg, p['scale'], p['sigmas'])
    deviation = np.repeat(np.abs(rgb - b_ref).mean(2, keepdims=True), 3, 2)
    texture = _nconv(deviation, w_bg, p['scale'], p['sigmas'])[..., 0]   # how far real background strays from its estimate
    d = f_ref - b_ref
    sep = np.sqrt((d * d).sum(2))
    a_colour = np.clip(((rgb - b_ref) * d).sum(2) / np.maximum(sep * sep, 1e-6), 0, 1)
    residual = np.sqrt(((rgb - (b_ref + a_colour[..., None] * d)) ** 2).sum(2))
    evidence = (_smooth(p['sep_lo'], p['sep_hi'], sep) * (1 - _smooth(p['res_lo'], p['res_hi'], residual))
                * (1 - _smooth(p['tex_lo'], p['tex_hi'], texture)))
    evidence = np.clip(cv2.GaussianBlur(evidence.astype(np.float32), (0, 0), p['conf_sigma']), 0, 1)
    conf = evidence * (1 - _smooth(p['keep_lo'], p['keep_hi'], alpha))   # near-opaque pixels stay exactly as refined
    new = (alpha - conf * np.maximum(alpha - a_colour, 0)).astype(np.float32)
    lowered_by_prior = 0
    if prior is not None:
        smooth_bg = 1 - _smooth(p['tex_lo'], p['tex_hi'], texture)
        blown = (1 - _smooth(p['sep_lo'], p['sep_hi'], sep)) * _smooth(p['bright_lo'], p['bright_hi'], b_ref.mean(2)) * smooth_bg
        blown = np.clip(cv2.GaussianBlur(blown.astype(np.float32), (0, 0), p['conf_sigma']), 0, 1)
        conf_p = blown * (1 - _smooth(p['keep_lo'], p['keep_hi'], alpha))
        step = (new - conf_p * np.maximum(new - prior, 0)).astype(np.float32)
        lowered_by_prior = int((new - step > .02).sum())
        new = step
    require_f32(new)
    if (new > alpha).any() or new.min() < 0:
        raise ValueError('Veil removal must only lower coverage within [0, 1]')
    drop = alpha - new
    return new, {'pixels_lowered_over_0.02': int((drop > .02).sum()), 'prior_branch_pixels_over_0.02': lowered_by_prior,
                 'max_drop': float(drop.max()),
                 'mean_A_before': float(alpha.mean()), 'mean_A_after': float(new.mean())}


def _rows(producer):
    ledger = read_json(Path(producer) / 'frame-ledger.json')
    if ledger['frame_count'] != len(ledger['frames']):
        raise ValueError('Refined ledger is incomplete')
    return ledger


def compute_worker(out):
    """CPU python: new A and re-estimated F for every frame not yet done (resumable, input-bound)."""
    import numpy as np
    from PIL import Image
    from pymatting import estimate_foreground_ml
    from .refine import ML
    out = Path(out).resolve()
    plan = read_json(out / 'plan.json')
    producer = Path(plan['producer'])
    for row in plan['frames']:
        local = row['local_index']
        work = out / f'working/local{local:02d}'
        receipt = work / 'devail.json'
        if receipt.exists():
            done = read_json(receipt)
            if done['binding'] != row['binding']:
                raise ValueError('Existing devail frame bound to different inputs: ' + str(work))
            continue
        work.mkdir(parents=True, exist_ok=True)
        if any((work / n).exists() for n in ('alpha.npy', 'foreground.npy')):
            raise RuntimeError('Partial devail files without receipt; preserved: ' + str(work))
        src = producer / f'working/local{local:02d}'
        alpha = np.load(src / 'alpha.npy', allow_pickle=False)
        fg = np.load(src / 'foreground.npy', allow_pickle=False)
        if pixel_sha(alpha) != row['binding']['A_pixel_sha256'] or pixel_sha(fg) != row['binding']['F_pixel_sha256']:
            raise ValueError('Refined working A/F differ from the refined ledger at local %d' % local)
        with Image.open(row['binding']['source']['path']) as image:
            rgb8 = np.asarray(image.convert('RGB'))
        if sha(row['binding']['source']['path']) != row['binding']['source']['sha256']:
            raise ValueError('Source frame changed')
        rgb = rgb8.astype(np.float32) / 255
        prior_receipt = read_json(work / 'prior.json')
        if prior_receipt['raw_prior_sha256'] != row['binding']['raw_prior']['sha256']:
            raise ValueError('Prior copy bound to a different raw prior at local %d' % local)
        prior = np.load(work / 'prior.npy', allow_pickle=False)
        if pixel_sha(prior) != prior_receipt['pixel_sha256']:
            raise ValueError('Prior copy changed at local %d' % local)
        started = time.perf_counter()
        new, stats = devail_alpha(rgb, alpha, fg, plan['params'], prior)
        new.setflags(write=False)
        before = pixel_sha(new)
        fg_new = estimate_foreground_ml(rgb8.astype(np.float64) / 255., new.astype(np.float64), **ML).astype(np.float32)
        require_f32(fg_new)
        if pixel_sha(new) != before:
            raise ValueError('Foreground estimation modified alpha')
        np.save(work / 'alpha.npy', new, allow_pickle=False)
        np.save(work / 'foreground.npy', fg_new, allow_pickle=False)
        save_json(receipt, {'method': METHOD, 'binding': row['binding'], 'params': plan['params'], 'ML_parameters': ML,
                            'A_pixel_sha256': before, 'F_pixel_sha256': pixel_sha(fg_new), 'stats': stats,
                            'seconds': time.perf_counter() - started})
        print(json.dumps({'devail_frame': local, **stats}), flush=True)
    return {'phase': 'compute', 'frames': len(plan['frames'])}


def run_devail(producer, out, params=None):
    """Orchestrator (media python): plan -> CPU compute worker -> F32 EXR pack -> new frame ledger."""
    import numpy as np
    from .media import white_alpha, write_exr
    producer = Path(producer).resolve(strict=True); out = Path(out).resolve()
    ledger = _rows(producer)
    plan_rows = []
    for row in ledger['frames']:
        plan_rows.append({'local_index': row['local_index'], 'binding': {
            'source': row['inputs']['source'], 'A_pixel_sha256': row['A_pixel_sha256'],
            'F_pixel_sha256': row['F_pixel_sha256'], 'refined_alpha': row['inputs']['alpha'],
            'refined_foreground': row['inputs']['foreground'], 'raw_prior': row['inputs']['raw_prior']}})
    plan = {'method': METHOD, 'producer': str(producer), 'producer_ledger_sha256': sha(producer / 'frame-ledger.json'),
            'implementation_sha256': sha(Path(__file__)), 'params': dict(PARAMS, **(params or {})), 'frames': plan_rows}
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'plan.json').exists():
        if read_json(out / 'plan.json') != plan:
            raise ValueError('Existing devail output has a different plan; use a new folder')
    else:
        save_json(out / 'plan.json', plan)
    from .media import read_exr
    for row in plan_rows:  # the CPU worker cannot read EXR: hand it the raw prior A as a bound .npy copy
        work = out / f"working/local{row['local_index']:02d}"
        if (work / 'prior.json').exists():
            continue
        work.mkdir(parents=True, exist_ok=True)
        if sha(row['binding']['raw_prior']['path']) != row['binding']['raw_prior']['sha256']:
            raise ValueError('Raw prior changed: ' + row['binding']['raw_prior']['path'])
        prior = read_exr(row['binding']['raw_prior']['path'])['A']
        np.save(work / 'prior.npy', prior, allow_pickle=False)
        save_json(work / 'prior.json', {'raw_prior_sha256': row['binding']['raw_prior']['sha256'], 'pixel_sha256': pixel_sha(prior)})
    cfg = read_json(producer / 'plan.json')['config']
    with (out / 'devail-compute.log').open('ab') as stream:
        command([cfg['cpu_python'], '-B', '-m', 'pipeline', '_devail_worker', '--out', out], cwd=REPO,
                stdout=stream, stderr=stream, timeout=1800 + 120 * len(plan_rows))
    rows = []
    for row in ledger['frames']:
        local = row['local_index']; index = local + 1
        work = out / f'working/local{local:02d}'
        receipt = read_json(work / 'devail.json')
        alpha = np.load(work / 'alpha.npy', allow_pickle=False); fg = np.load(work / 'foreground.npy', allow_pickle=False)
        if pixel_sha(alpha) != receipt['A_pixel_sha256'] or pixel_sha(fg) != receipt['F_pixel_sha256']:
            raise ValueError('Devail working data changed at local %d' % local)
        paths = {'alpha': out / f'assets/alpha_rgba_float32/alpha_{index:05d}.exr',
                 'foreground': out / f'assets/foreground_rgb_float32/foreground_{index:05d}.exr'}
        if not paths['alpha'].exists():
            white_alpha(paths['alpha'], alpha)
        if not paths['foreground'].exists():
            write_exr(paths['foreground'], {c: fg[:, :, j] for j, c in enumerate('RGB')}, 'BT709-code-values')
        result = {k: row[k] for k in ('local_index', 'source_frame_index', 'file_index', 'time_seconds')}
        result.update(method=ledger['method'] + '__' + METHOD,
                      inputs={'source': row['inputs']['source'], 'raw_prior': row['inputs']['raw_prior'],
                              'refined_alpha': row['inputs']['alpha'], 'refined_foreground': row['inputs']['foreground'],
                              **{k: {'path': str(p), 'sha256': sha(p)} for k, p in paths.items()}},
                      A_pixel_sha256=receipt['A_pixel_sha256'], F_pixel_sha256=receipt['F_pixel_sha256'],
                      devail_stats=receipt['stats'], refined_alpha_preserved=True)
        rows.append(result)
    new = {k: v for k, v in ledger.items() if k != 'frames'}
    new.update(method=ledger['method'] + '__' + METHOD, frames=rows, devail_params=plan['params'],
               alpha='refined ViTMatte A lowered only (a) where colour evidence over a smooth background shows background, or (b) where a blown-out bright smooth background makes colour ambiguous, toward the LTX raw prior; refined A/F preserved in producer',
               visual_approval=False)
    save_json(out / 'frame-ledger.json', new)
    return {'status': 'DEVAILED', 'frames': len(rows), 'ledger': str(out / 'frame-ledger.json')}
