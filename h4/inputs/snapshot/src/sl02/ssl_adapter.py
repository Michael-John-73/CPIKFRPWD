"""Pinned official SSL extractor; torch is imported only when constructed."""
from pathlib import Path
import importlib
import subprocess
import sys
import numpy as np
from .contracts import sha256


_DINO_HEAD_KEYS = {f'head.mlp.{layer}.{kind}' for layer in (0,2,4) for kind in ('weight','bias')} | {
    'head.last_layer.weight_g','head.last_layer.weight_v'}


def _load_pinned_checkpoint(torch,path):
    # These numeric constructors occur in the official pinned training checkpoint.
    # Keep weights_only=True; do not allow arbitrary globals or persist allowlists.
    core=np._core if hasattr(np,'_core') else np.core
    allowed=[core.multiarray.scalar,(core.multiarray.scalar,'numpy.core.multiarray.scalar'),np.dtype,
             type(np.dtype('float64')),type(np.dtype('float32'))]
    with torch.serialization.safe_globals(allowed):
        return torch.load(path,map_location='cpu',weights_only=True)


def _clean_encoder_state(state):
    while isinstance(state,dict) and any(k in state for k in ['teacher','state_dict','model_state_dict']):
        state=next(state[k] for k in ['teacher','state_dict','model_state_dict'] if k in state)
    if not isinstance(state,dict):raise ValueError('Encoder state_dict required')
    cleaned={};removed=[];projection=[]
    for key,value in state.items():
        while key.startswith(('module.','backbone.')):key=key.split('.',1)[1]
        if key in ['fc.weight','fc.bias']:
            removed.append(key);continue
        if key.startswith('head.'):
            if key not in _DINO_HEAD_KEYS:raise ValueError('Unknown DINO projection key: '+key)
            projection.append(key);continue
        if key in cleaned:raise ValueError('Duplicate normalized encoder key: '+key)
        cleaned[key]=value
    if projection and set(projection)!=_DINO_HEAD_KEYS:raise ValueError('Incomplete official DINO projection head')
    return cleaned,removed,sorted(projection)


class SSLAdapter:
    def __init__(self, cfg):
        self.cfg = dict(cfg.get('assets', cfg))
        c = self.cfg
        required = ['official_repo', 'official_commit', 'encoder_path', 'encoder_sha256',
                    'whitening_path', 'whitening_sha256', 'max_image_pixels']
        if any(c.get(k) in (None, '') for k in required):
            raise ValueError('Unresolved SSL assets')
        if c.get('device', 'cuda') != 'cuda' or c.get('dtype', 'float32') != 'float32':
            raise ValueError('CUDA float32 required; CPU fallback forbidden')
        if c.get('model_name', 'resnet50') != 'resnet50' or c.get('whitening_mode', 'whitening') != 'whitening':
            raise ValueError('Only official resnet50 whitening is supported')
        if type(c['max_image_pixels']) is not int or c['max_image_pixels'] < 1:
            raise ValueError('Positive max_image_pixels required')
        repo = Path(c['official_repo']).resolve(strict=True)
        def git(*args):
            return subprocess.check_output(['git', '-C', str(repo), *args], text=True).strip()
        commit = git('rev-parse', 'HEAD')
        if len(c['official_commit']) != 40 or commit.lower() != c['official_commit'].lower():
            raise ValueError('Official full commit mismatch')
        if git('status', '--porcelain', '--untracked-files=all'):
            raise ValueError('Official checkout must be clean, including untracked files')
        for key in ['encoder', 'whitening']:
            if sha256(c[key + '_path']).lower() != c[key + '_sha256'].lower():
                raise ValueError(key + ' SHA256 mismatch')
        import torch
        import torchvision
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable; no CPU fallback')
        self.torch = torch
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.device = torch.device('cuda')
        backbone = torchvision.models.resnet50(weights=None)
        backbone.fc = torch.nn.Identity()
        cleaned, removed, projection_removed = _clean_encoder_state(_load_pinned_checkpoint(torch,c['encoder_path']))
        expected = backbone.state_dict()
        if set(cleaned) != set(expected):
            raise ValueError('Strict encoder keys mismatch: missing=%s unexpected=%s' %
                             (sorted(set(expected)-set(cleaned)), sorted(set(cleaned)-set(expected))))
        if any(tuple(cleaned[k].shape) != tuple(expected[k].shape) for k in expected):
            raise ValueError('Encoder tensor shape mismatch')
        if any(cleaned[k].dtype != expected[k].dtype for k in expected):
            raise ValueError('Encoder dtype mismatch with baseline FP32 model')
        if any(value.is_floating_point() and not torch.isfinite(value).all() for value in cleaned.values()):
            raise ValueError('Nonfinite encoder state')
        backbone.load_state_dict(cleaned, strict=True)
        white = _load_pinned_checkpoint(torch,c['whitening_path'])
        if not isinstance(white, dict) or not {'weight', 'bias'} <= set(white):
            raise ValueError('Official whitening weight/bias required')
        weight, bias = white['weight'], white['bias']
        if weight.ndim != 2 or bias.ndim != 1 or len(bias) != weight.shape[0] or weight.shape[1] != 2048:
            raise ValueError('Whitening shape mismatch')
        if not torch.isfinite(weight).all() or not torch.isfinite(bias).all():
            raise ValueError('Nonfinite whitening state')
        # Official utils.load_normalization_layer: D is INPUT dimension.
        dim = int(weight.shape[1])
        layer = torch.nn.Linear(dim, int(weight.shape[0]))
        with torch.no_grad():
            layer.weight.copy_(dim * weight)
            layer.bias.copy_(dim * bias)
        self.model = torch.nn.Sequential(backbone, layer).to(self.device, dtype=torch.float32).eval()
        self.model.requires_grad_(False)
        self.dimension = int(weight.shape[0])
        old_path = list(sys.path)
        old_bytecode_policy = sys.dont_write_bytecode
        sys.dont_write_bytecode = True
        sys.path.insert(0, str(repo))
        try:
            modules = [importlib.import_module(name) for name in ['utils_img', 'decode', 'utils']]
            if any(not Path(m.__file__).resolve().is_relative_to(repo) for m in modules):
                raise ValueError('Official module shadowed by another import')
            self.transform = modules[0].default_transform
            self.decode = modules[1].decode_0bit
        finally:
            sys.path[:] = old_path
            sys.dont_write_bytecode = old_bytecode_policy
        self.sample_chunk = self.key_chunk = 1
        self.extract_batch_size=32
        profile=Path(__file__).resolve().parents[2]/'reports/local_gpu_profile.json'
        if profile.exists():
            import json
            self.extract_batch_size=int(json.loads(profile.read_text(encoding='utf-8'))['recommended_batch'])
        self.model=self.model.to(memory_format=torch.channels_last)
        self.load_report = {'official_commit': commit, 'clean_checkout': True,
                            'encoder_sha256': c['encoder_sha256'], 'whitening_sha256': c['whitening_sha256'],
                            'removed_classifier_keys': removed, 'strict_encoder_load': True,
                            'removed_unused_DINO_projection_keys': projection_removed,
                            'checkpoint_loader': 'weights_only_with_restricted_numpy_scalar_metadata',
                            'whitening_rule': 'D*weight,D*bias; D=weight.shape[1]',
                            'dimension': self.dimension, 'device': 'cuda', 'dtype': 'float32',
                            'extractor_batch_size': self.extract_batch_size, 'transform': 'official utils_img.default_transform'}
        self.load_report.update(total_parameters=sum(p.numel() for p in self.model.parameters()),
                                trainable_parameters=sum(p.numel() for p in self.model.parameters() if p.requires_grad),
                                optimizer_parameters=0, eval_mode=not self.model.training,
                                sample_chunk=1, key_chunk=1, tf32=False)

    def _image(self, path):
        from PIL import Image
        with Image.open(path) as img:
            if img.width * img.height > self.cfg['max_image_pixels']:
                raise ValueError('Image exceeds max_image_pixels')
            return img.convert('RGB').copy()

    def extract(self, paths):
        from .execution import active_runtime,safe_point,fingerprint,digest
        rt=active_runtime();features=np.full((len(paths),self.dimension),np.nan,dtype=np.float32);failures=[]
        start=0;batch_size=getattr(self,'extract_batch_size',32)
        while start<len(paths):
            safe_point('SSL feature extraction',completed=start,total=len(paths),unit='images')
            stop=min(len(paths),start+batch_size);part=paths[start:stop]
            identity={'assets':self.cfg,'files':[(str(p),digest(p)) for p in part],
                      'failure_indices':'batch_local_v1'}
            cached=rt.load_unit('extract',identity) if rt else None
            if cached is not None:
                features[start:stop]=cached['features']
                failures.extend(dict(row,index=start+row['index']) for row in cached['failures'])
                start=stop;continue
            rows=[];valid_indices=[];part_failures=[]
            for i,path in enumerate(part):
                try:rows.append(self.transform(self._image(path)));valid_indices.append(i)
                except Exception as ex:part_failures.append({'index':i,'path':str(path),'error':str(ex)})
            if rows:
                batch=None
                try:
                    # Different transformed image sizes are processed individually.
                    if len({tuple(x.shape) for x in rows})>1:
                        outputs=[]
                        for x in rows:
                            with self.torch.inference_mode():outputs.append(self.model(x.unsqueeze(0).to(self.device)).cpu().numpy()[0])
                        values=np.asarray(outputs)
                    else:
                        batch=self.torch.stack(rows).pin_memory().to(self.device,non_blocking=True,memory_format=self.torch.channels_last)
                        with self.torch.inference_mode():values=self.model(batch).cpu().numpy()
                    if values.shape != (len(valid_indices),self.dimension):
                        raise ValueError('Unexpected encoder result shape')
                    for idx,row in zip(valid_indices,values):
                        if not np.isfinite(row).all() or np.linalg.norm(row.astype(float))==0:
                            part_failures.append({'index':idx,'path':str(part[idx]),'error':'Invalid extracted feature'})
                        else:
                            features[start+idx]=row
                except self.torch.cuda.OutOfMemoryError:
                    batch=None
                    self.torch.cuda.empty_cache()
                    if batch_size<=1:raise RuntimeError('OOM at batch1: close GPU applications and respond to failure request')
                    batch_size=max(1,batch_size//2);safe_point('OOM batch reduction',details={'new_batch':batch_size});continue
            failures.extend(dict(row,index=start+row['index']) for row in part_failures)
            if rt:rt.save_unit('extract',identity,{'features':features[start:stop],'failures':part_failures})
            start=stop
        return features,failures

    def _scores(self, features, keys, angles):
        torch = self.torch
        f, k, a = np.asarray(features), np.asarray(keys), np.asarray(angles, dtype=float)
        if f.ndim != 2 or f.shape[1] != self.dimension or k.ndim != 2 or k.shape[1] != self.dimension:
            raise ValueError('Expected features[N,d], keys[U,d]')
        if not np.issubdtype(f.dtype, np.floating) or not np.isfinite(f).all() or np.any(~np.any(f != 0, axis=1)):
            raise ValueError('Scoring requires finite floating nonzero feature rows; invalid rows must be audited separately')
        if a.ndim != 1 or not len(a) or not np.isfinite(a).all() or np.any((a <= 0) | (a >= np.pi/2)):
            raise ValueError('Angles must lie strictly between 0 and pi/2 radians')
        if not np.isfinite(k).all() or not np.allclose(np.linalg.norm(k.astype(float), axis=1), 1, atol=1e-6):
            raise ValueError('Unit finite keys required')
        if self.sample_chunk < 1 or self.key_chunk < 1:
            raise ValueError('Positive score chunks required')
        result = np.full((len(f), len(k), len(a)), np.nan, dtype=np.float32)
        with torch.inference_mode():
            rho = torch.tensor(1 + np.tan(a)**2, dtype=torch.float32, device=self.device)
            if not bool(torch.isfinite(rho).all()):
                raise FloatingPointError('Nonfinite FP32 hypercone coefficient')
            for start in range(0, len(f), self.sample_chunk):
                if start % 32 == 0:
                    from .execution import safe_point
                    safe_point('Official FP32 detector scores',completed=start,total=len(f),unit='images')
                ft = torch.as_tensor(f[start:start+self.sample_chunk], dtype=torch.float32, device=self.device)
                if not bool(torch.isfinite(ft).all()):
                    raise FloatingPointError('Feature conversion overflowed FP32; no detection label emitted')
                norm = torch.norm(ft, dim=-1)
                if not bool(torch.isfinite(norm).all()) or not bool((norm > 0).all()):
                    raise FloatingPointError('FP32 feature norm overflow/underflow; no detection label emitted')
                # Preserve official arithmetic. Check its intermediates instead of
                # renormalizing features and thereby changing the strict event.
                norm_squared = norm**2
                if not bool(torch.isfinite(norm_squared).all()) or not bool((norm_squared > 0).all()):
                    raise FloatingPointError('FP32 squared norm overflow/underflow; no detection label emitted')
                for key_start in range(0, len(k), self.key_chunk):
                    carrier = torch.as_tensor(k[key_start:key_start+self.key_chunk], dtype=torch.float32, device=self.device)
                    dot = ft @ carrier.T
                    if not bool(torch.isfinite(dot).all()):
                        raise FloatingPointError('Nonfinite FP32 carrier dot product; no detection label emitted')
                    r = rho[None, None, :] * dot[:, :, None]**2 - norm[:, None, None]**2
                    if not bool(torch.isfinite(r).all()):
                        raise FloatingPointError('Nonfinite FP32 hypercone score; no detection label emitted')
                    result[start:start+len(ft), key_start:key_start+len(carrier)] = r.cpu().numpy()
        return result

    def events(self, features, keys, angles):
        scores = self._scores(features, keys, angles)
        if not np.isfinite(scores).all():
            raise FloatingPointError('Nonfinite hypercone score cannot be a negative event')
        return scores > 0

    def audit(self, paths, keys, angles):
        torch = self.torch
        features, failures = self.extract(paths)
        norms=np.linalg.norm(features.astype(float),axis=1)
        valid=np.isfinite(features).all(1)&np.isfinite(norms)&(norms>0)
        scores=np.full((len(features),len(keys),len(angles)),np.nan,dtype=np.float32)
        for i in np.flatnonzero(valid):
            try:scores[i]=self._scores(features[i:i+1],keys,angles)[0]
            except FloatingPointError as exc:
                valid[i]=False
                failures.append({'index':int(i),'path':str(paths[i]),'error':str(exc)})
        cached = scores > 0
        actual = np.zeros_like(cached)
        direct_r = np.full(scores.shape, np.nan, dtype=float)
        errors = []
        class Cached(torch.nn.Module):
            def __init__(self, row):
                super().__init__()
                self.register_buffer('row', torch.as_tensor(row, dtype=torch.float32, device='cuda').reshape(1, -1))
            def forward(self, image):
                return self.row
        live_mismatch = 0
        for i, path in enumerate(paths):
            if not valid[i]:
                continue
            image = self._image(path)
            model = Cached(features[i]).eval()
            for u, key in enumerate(keys):
                carrier = torch.as_tensor(key, dtype=torch.float32, device=self.device).reshape(1, -1)
                for l, angle in enumerate(angles):
                    try:
                        with torch.inference_mode():
                            decoded = self.decode([image], carrier, float(angle), model)
                        direct_r[i, u, l] = float(decoded[0]['R'])
                        if not np.isfinite(direct_r[i,u,l]):raise FloatingPointError('Nonfinite official score')
                        actual[i, u, l] = direct_r[i, u, l] > 0
                        if u == 0 and l == 0:
                            with torch.inference_mode():
                                live = self.decode([image], carrier, float(angle), self.model)
                            live_r=float(live[0]['R'])
                            if not np.isfinite(live_r):raise FloatingPointError('Nonfinite live score')
                            live_mismatch += int((live_r > 0) != actual[i, u, l])
                    except Exception as exc:
                        errors.append({'index': i, 'key': u, 'angle': l, 'error': str(exc)})
        unit = np.zeros_like(features, dtype=float)
        unit[valid] = features[valid] / norms[valid, None]
        ideal_score = (unit @ np.asarray(keys, dtype=float).T)**2
        ideal = (ideal_score[:, :, None] > np.cos(np.asarray(angles))[None, None, :]**2) & valid[:, None, None]
        antipodal=np.zeros_like(cached)
        if valid.any():antipodal[valid]=self.events(features[valid], -np.asarray(keys), angles)
        count = int(np.count_nonzero((actual != cached) & valid[:, None, None]))
        ideal_count = int(np.count_nonzero((ideal != cached) & valid[:, None, None]))
        antipodal_count = int(np.count_nonzero(cached != antipodal))
        compared = valid[:, None, None] & np.isfinite(direct_r)
        score_match = bool(compared.any() and np.allclose(scores[compared], direct_r[compared], rtol=1e-6, atol=1e-7))
        report = {'status': 'TECH_PASS' if valid.all() and not failures and not errors and not count and not ideal_count and not live_mismatch and not antipodal_count and score_match else 'BLOCKED',
                'load_report': self.load_report, 'n_images': len(paths), 'failures': failures, 'decode_errors': errors,
                'official_cached_event_mismatches': count, 'official_live_first_query_mismatches': live_mismatch,
                'ideal_cone_mismatches': ideal_count, 'antipodal_mismatches': antipodal_count,
                'official_R_score_match': score_match,
                'strict_ties': int(np.count_nonzero(scores == 0)), 'scores': scores,
                'official_R': direct_r, 'events': np.where(compared,actual,None).tolist(), 'features': features,
                'valid_score_rows':valid.tolist(),'invalid_policy': 'all requested rows retained; unavailable labels are null'}
        def finite_json(value):
            if isinstance(value, np.ndarray): return finite_json(value.tolist())
            if isinstance(value, (np.floating, float)) and not np.isfinite(value): return None
            if isinstance(value, dict): return {key:finite_json(item) for key,item in value.items()}
            if isinstance(value, list): return [finite_json(item) for item in value]
            return value
        return finite_json(report)
