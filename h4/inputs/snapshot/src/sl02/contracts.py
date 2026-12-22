"""Data, identity and configuration contracts shared by command-line tools."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import math
import re
import numpy as np

def utcnow():
    return datetime.now(timezone.utc).isoformat()

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()

def canonical_hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()).hexdigest()

def algorithm_config_hash(cfg):
    # Practical margins and provenance evidence are finalized at F08; algorithm/data
    # changes require repeating the affected technical sequence from F02.
    return canonical_hash({k:v for k,v in cfg.items() if k not in {'margins','margin_basis','numerical_basis','independence_basis'}})

def _unique_pairs(pairs):
    result={}
    for key,value in pairs:
        if key in result: raise ValueError('Duplicate JSON key: '+key)
        result[key]=value
    return result

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'),object_pairs_hook=_unique_pairs,
                      parse_constant=lambda x: (_ for _ in ()).throw(ValueError('Nonfinite JSON: '+x)))

def jsonable(obj):
    if isinstance(obj,np.ndarray): return obj.tolist()
    if isinstance(obj,np.generic): return obj.item()
    if isinstance(obj,Path): return str(obj)
    raise TypeError(type(obj).__name__)

def write_json(path,value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False,default=jsonable)+'\n',encoding='utf-8')

def append_jsonl(path,value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a',encoding='utf-8') as stream:
        stream.write(json.dumps(value,ensure_ascii=False,allow_nan=False,default=jsonable)+'\n')

def normalize_rows(features):
    f=np.asarray(features)
    if f.ndim!=2 or f.shape[1]<2 or not np.issubdtype(f.dtype,np.floating):
        raise ValueError('features must be floating [N,d], d>=2')
    norms=np.linalg.norm(f.astype(np.float64),axis=1)
    valid=np.isfinite(f).all(axis=1)&np.isfinite(norms)&(norms>0)
    u=np.zeros(f.shape,dtype=np.float64)
    u[valid]=f[valid]/norms[valid,None]
    return u,valid,norms

def uniform_keys(number,dimension,seed):
    if type(number)!=int or number<1 or dimension<2: raise ValueError('Invalid key shape')
    z=np.random.default_rng(seed).normal(size=(number,dimension))
    return z/np.linalg.norm(z,axis=1,keepdims=True)

def source_fingerprint(root):
    root=Path(root)
    paths=sorted([*root.glob('src/**/*.py'),*root.glob('scripts/**/*.py'),*root.glob('tests/*.py'),
                  *root.glob('scripts/PAPER9.ps1')])
    return canonical_hash({str(p.relative_to(root)).replace('\\','/'):sha256(p) for p in paths})

TOP={'study_id','protocol_version','mode','project_root','dimension','nominal_tails','n_fit','n_selection',
     'n_test','selection_keys','test_keys','family_error','margins','margin_basis','seeds','candidates',
     'numerics','optimizer','assets','source_manifest','independence_basis','numerical_basis',
     'cost_query_count','development_budget','calibration_bins'}
SEEDS={'fit','selection','test','selection_keys','test_keys','model','tail_selection','tail_test'}
NUMERICS={'n_normalizer','n_cone','repeats','ess_fraction_min','relative_se_max','logz_sd_max'}
OPTIMIZER={'maxiter','ftol','gtol','maxls','maxcor','maxfun'}
ASSETS={'official_repo','official_commit','encoder_path','encoder_sha256','whitening_path','whitening_sha256',
        'device','dtype','model_name','whitening_mode','max_image_pixels'}

def _keys(obj,expected,label):
    if not isinstance(obj,dict) or set(obj)!=expected:
        raise ValueError(f'{label}: missing={expected-set(obj) if isinstance(obj,dict) else expected}, unknown={set(obj)-expected if isinstance(obj,dict) else set()}')

def _positive_int(x,label,minimum=1):
    if type(x)!=int or x<minimum: raise ValueError(label+' must be integer >= '+str(minimum))

def _real_number(x,label,minimum=None,maximum=None):
    if type(x) not in (int,float) or not math.isfinite(x): raise ValueError(label+' must be a finite real number')
    if minimum is not None and x<minimum: raise ValueError(label+' below range')
    if maximum is not None and x>maximum: raise ValueError(label+' above range')

def validate_config(cfg,require_real=False,require_freeze=False):
    _keys({k:v for k,v in cfg.items() if k not in {'training_objective','selection_tail_weights'}},TOP,'config')
    objective=cfg.get('training_objective')
    if objective is not None:
        if not isinstance(objective,dict) or set(objective)-{'nll_weight','ridge_weight'}:raise ValueError('training_objective supports nll_weight/ridge_weight')
        for key,value in objective.items():
            _real_number(value,key,0)
            if key=='nll_weight' and value<=0:raise ValueError('positive NLL weight required')
    weights=cfg.get('selection_tail_weights')
    if weights is not None:
        w=np.asarray(weights,dtype=float)
        if w.shape!=(len(cfg['nominal_tails']),) or not np.isfinite(w).all() or (w<0).any() or not np.isclose(w.sum(),1):raise ValueError('selection_tail_weights must be finite nonnegative and sum to 1')
    if cfg['mode'] not in ('synthetic_diagnostic','real_ssl'): raise ValueError('mode')
    for name in ['study_id','protocol_version','project_root']:
        if not isinstance(cfg[name],str) or not cfg[name].strip(): raise ValueError(name)
    for name in ['study_id','protocol_version']:
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,127}',cfg[name]): raise ValueError(name+' must be a path-safe identifier')
    for name in ['dimension','n_fit','n_selection','n_test','selection_keys','test_keys','cost_query_count','calibration_bins']:
        _positive_int(cfg[name],name,2 if name=='dimension' else 1)
    tails=np.asarray(cfg['nominal_tails'],dtype=float)
    if tails.ndim!=1 or not len(tails) or not np.isfinite(tails).all() or np.any((tails<=0)|(tails>=1)) or len(np.unique(tails))!=len(tails): raise ValueError('nominal_tails')
    _real_number(cfg['family_error'],'family_error',0,1)
    if not 0<cfg['family_error']<1: raise ValueError('family_error')
    _keys(cfg['seeds'],SEEDS,'seeds')
    for k,v in cfg['seeds'].items(): _positive_int(v,'seed '+k,0)
    if len(set(cfg['seeds'].values()))!=len(SEEDS): raise ValueError('RNG streams must be distinct')
    derived=[value+offset for offset in [0,1000000,2000000] for value in cfg['seeds'].values()]
    if len(set(derived))!=len(derived): raise ValueError('Development and final RNG namespaces must not overlap')
    _keys(cfg['margins'],{'B0','B2'},'margins')
    for v in cfg['margins'].values():
        if v is not None and (isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or v<=0): raise ValueError('margin must be null or positive')
    numeric = cfg['numerics']
    if not isinstance(numeric, dict):
        raise ValueError('numerics must be an object')
    methods = {'bingham_estimator': {'uniform_sphere_v1', 'tilted_gaussian_v1'},
               'acg_tail_method': {'conditional_cone_mc', 'gaussian_quadrature_v1'}}
    _keys(numeric, NUMERICS | (methods.keys() & numeric.keys()), 'numerics')
    for name in methods.keys() & numeric.keys():
        if not isinstance(numeric[name], str) or numeric[name] not in methods[name]:
            raise ValueError('Unknown numerical method for ' + name)
    _keys(cfg['optimizer'],OPTIMIZER,'optimizer')
    for key in ['n_normalizer','n_cone','repeats']: _positive_int(cfg['numerics'][key],key,2)
    for key in ['ess_fraction_min','relative_se_max','logz_sd_max']:
        _real_number(cfg['numerics'][key],key,0,1)
        if not 0<cfg['numerics'][key]<=1: raise ValueError('numerics '+key)
    for key in ['maxiter','maxls','maxcor','maxfun']: _positive_int(cfg['optimizer'][key],key)
    for key in ['ftol','gtol']:
        _real_number(cfg['optimizer'][key],key,0,1)
        if not 0<cfg['optimizer'][key]<1: raise ValueError('optimizer '+key)
    _keys(cfg['assets'],ASSETS,'assets')
    for name in ['source_manifest','independence_basis','margin_basis','numerical_basis']:
        if cfg[name] is not None and (not isinstance(cfg[name],str) or not cfg[name].strip()): raise ValueError(name+' must be null or path string')
    for name in ASSETS-{'max_image_pixels'}:
        value=cfg['assets'][name]
        if value is not None and (not isinstance(value,str) or not value.strip()): raise ValueError('asset type '+name)
    pixels=cfg['assets']['max_image_pixels']
    if pixels is not None: _positive_int(pixels,'max_image_pixels')
    if require_real and pixels is None: raise ValueError('max_image_pixels required for real extraction')
    if not cfg['candidates']: raise ValueError('empty candidates')
    for c in cfg['candidates']:
        _keys(c,{'rank','components','theta_bound','ridge','pi_min','starts'},'candidate')
        _positive_int(c['rank'],'rank')
        if c['rank']>=cfg['dimension'] or type(c['components'])!=int or c['components'] not in (1,2): raise ValueError('candidate rank/components')
        _positive_int(c['starts'],'starts')
        for key in ['theta_bound','ridge','pi_min']: _real_number(c[key],key,0)
        if c['theta_bound']<=0 or not 0<c['pi_min']<.5: raise ValueError('candidate bounds')
        if numeric.get('bingham_estimator') == 'tilted_gaussian_v1':
            from .bingham_tilted import check_domain
            check_domain(cfg['dimension'], c['rank'], c['theta_bound'])
    _keys(cfg['development_budget'],{'max_candidates','max_revisions','max_restarts'},'development_budget')
    for k,v in cfg['development_budget'].items(): _positive_int(v,k,0)
    if len(cfg['candidates'])>cfg['development_budget']['max_candidates'] or max(c['starts'] for c in cfg['candidates'])>cfg['development_budget']['max_restarts']: raise ValueError('development budget exceeded')
    if require_real:
        if cfg['mode']!='real_ssl': raise ValueError('Real stage refuses synthetic data')
        for key in ASSETS-{'max_image_pixels'}:
            if cfg['assets'][key] is None or cfg['assets'][key]=='': raise ValueError('Unresolved asset: '+key)
        if cfg['assets']['device']!='cuda' or cfg['assets']['dtype']!='float32': raise ValueError('Baseline CUDA float32 required')
        if not cfg['source_manifest']: raise ValueError('Real source manifest missing')
    if require_freeze:
        validate_config(cfg,require_real=True)
        if any(v is None for v in cfg['margins'].values()) or not cfg['margin_basis'] or not cfg['numerical_basis'] or not cfg['independence_basis']: raise ValueError('Cannot freeze without practical margins, source provenance and numerical evidence')
    return cfg

def save_bank(path,features,ids,groups,split,domain,identity,events=None):
    f=np.asarray(features); u,valid,norms=normalize_rows(f)
    ids=np.asarray(ids,dtype=str); groups=np.asarray(groups,dtype=str)
    if len(ids)!=len(f) or len(groups)!=len(f) or len(set(ids))!=len(ids) or len(set(groups))!=len(groups): raise ValueError('one unique representative per source required')
    values=dict(features=f,ids=ids,groups=groups,valid=valid,split=np.array(split),domain=np.array(domain),identity=np.array(identity))
    if events is not None: values['events']=np.asarray(events,dtype=bool)
    np.savez_compressed(path,**values)

def load_bank(path,expected_split=None,identity=None):
    with np.load(path,allow_pickle=False) as bank:
        data={k:bank[k] for k in bank.files}
    needed={'features','ids','groups','valid','split','domain','identity'}
    if not needed<=set(data): raise ValueError('bank fields missing')
    u,valid,norms=normalize_rows(data['features'])
    if any(data[k].ndim!=1 or len(data[k])!=len(u) for k in ['ids','groups','valid']): raise ValueError('bank row IDs/mask must be 1D and match features')
    if not np.array_equal(valid,data['valid']): raise ValueError('bank valid mask mismatch')
    # Historical numeric 0/1 masks must select rows, not index rows 0 and 1.
    data['valid'] = valid
    if expected_split is not None and data['split'].item()!=expected_split: raise ValueError('bank split mismatch')
    if identity is not None and data['identity'].item()!=identity: raise ValueError('feature identity mismatch')
    if len(set(data['ids']))!=len(u) or len(set(data['groups']))!=len(u): raise ValueError('source duplicate')
    data.update(u=u,norms=norms)
    return data

def assert_disjoint(*banks):
    for field in ('ids','groups'):
        seen=set()
        for b in banks:
            values=set(b[field])
            if values&seen: raise ValueError('split overlap: '+field)
            seen|=values
