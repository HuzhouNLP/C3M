"""Isolated dev34 dual-axis runner: no inherited method artifacts."""
from __future__ import annotations
import argparse
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
import traceback
from runner import engine as e
from c3m.data.raw_nodes import load_manifest_bundles

BASE = Path(__file__).resolve().parent
DATA = Path(os.environ.get('C3M_DATASET_ROOT', '/path/to/dataset'))
MANIFESTS = Path(os.environ.get('C3M_MANIFEST_ROOT', '/path/to/manifests'))
OUT = Path(os.environ.get('C3M_OUTPUT_ROOT', 'outputs/ablation'))
METHOD = 'c3m-prospective-index'

def cells(axis='all'):
    length = [('h32k-c1','32k',24), ('h64k-c1','64k',24), ('h128k-c1','128k',24)]
    capacity = [(f'h128k-c{c}','128k',n) for c,n in
        [('0.25',6),('0.5',12),('0.75',18),('1',24),('1.25',30),('1.5',36),('1.75',42)]]
    return list(dict.fromkeys(length+capacity)) if axis == 'all' else (length if axis == 'fixed_capacity' else capacity)


def select_cells(available, labels: tuple[str, ...] | None):
    """Return an explicitly requested subset without changing matrix definitions."""
    if not labels:
        return available
    by_label = {label: (label, horizon, entries) for label, horizon, entries in available}
    requested = []
    for label in labels:
        if label not in by_label:
            raise ValueError(f'unknown cell {label!r}; available: {", ".join(by_label)}')
        if label not in requested:
            requested.append(label)
    return [by_label[label] for label in requested]

def baseline(n):
    if n not in (6,12,18,24,30,36,42): raise ValueError('unsupported capacity')
    return replace(e.BASELINE, index=replace(e.BASELINE.index, max_entries=n, leaf_capacity=n//6,
        max_active_text_tokens=4096*n//24, max_active_index_bytes=262144*n//24))

class LocalStore(e.Artifacts):
    def load(self, relative, dependency):
        if not (self.root / relative).exists(): return None
        return super().load(relative, dependency)

def inputs(h):
    manifest = MANIFESTS / f'dev34_{h}_horizon_v0.1.json'
    bundles = load_manifest_bundles(dataset_root=DATA, split_manifest_path=manifest, horizon=h)
    ids = [b.private_manifest.question_id for b in bundles]
    if len(ids) != 34 or len(set(ids)) != 34: raise RuntimeError('expected dev34')
    if e.Counter(b.private_manifest.question_type for b in bundles) != e.Counter(dict(zip(e.TYPES.values(),(11,6,8,5,4)))):
        raise RuntimeError('dev34 category distribution changed')
    if set(ids) & set(e.load_official_question_ids(DATA/'agent_subset_195.json')):
        raise RuntimeError('official195 question overlap')
    for b in bundles: e.assert_query_free(b.raw_episode.to_dict())
    return bundles, {}, {'manifest':e.file_hash(manifest),
        'dataset':e.file_hash(DATA/f'dataset_{h}.json'),'input':e.input_audit(bundles)}

def freeze(root,h,n,bundles,provenance,workers):
    config = {'scope':'dev34-c3m-dual-axis-v1','method':METHOD,'horizon':h,'trials':1,
        'question_ids':[b.private_manifest.question_id for b in bundles],
        'baseline':baseline(n).to_dict(),'fetch':e.FETCH.to_dict(),'provenance':provenance,
        'shared_sources':e.source_hashes(),'runner_sha256':e.file_hash(Path(__file__)),
        'entry_sha256':e.file_hash(BASE/'run_c3m_ablations.py'),'api_concurrency':128,'episode_workers':workers,
        'models':{'primary':e.PRIMARY,'fallback':e.FALLBACK,'base_url':os.environ.get('C3M_CHAT_BASE_URL'),'embedding_base_url':os.environ.get('C3M_EMBEDDING_BASE_URL')},
        'transport':{'routes':['azure-main','azure-eu','openai-main','openai-eu'],'max_attempts':4,
            'writer_tokens':2048,'answer_tokens':1024,'judge_tokens':1024},
        'inheritance':'validated vectors only; no index/retrieval/answer/judge inheritance',
        'recovery':'main C3M client; 3 JSON parsing attempts; CDRs-only 4096 overlay does not apply'}
    digest = e.canonical_digest(config)
    e.immutable(root/'run_config.private.json',{**config,'sha256':digest})
    return LocalStore(root,digest)

def run_jobs(jobs,workers,fn,logger,stage):
    failures = []
    with ThreadPoolExecutor(max_workers=max(1,min(workers,len(jobs) or 1))) as pool:
        futures = {pool.submit(fn,job):job[0] for job in jobs}
        for future in as_completed(futures):
            ref = futures[future]
            try:
                future.result()
                logger.emit({'event':'episode_completed','stage':stage,'request_id':ref})
            except Exception as error:
                frames = [{'file':Path(t.filename).name,'line':t.lineno,'function':t.name}
                          for t in traceback.extract_tb(error.__traceback__)]
                failures.append(ref)
                logger.emit({'event':'episode_failed','stage':stage,'request_id':ref,
                    'error_type':type(error).__name__,'frames':frames})
    if failures: raise RuntimeError(f'{stage}: {len(failures)} failed; downstream phases not started')

def report(store,bundles,vectors):
    scores, diagnostics = [], []
    for b in bundles:
        snap = store.load(f'indexes/{METHOD}/{b.raw_episode.episode_ref}.json',e.index_dep(b,vectors))
        if snap is None: raise RuntimeError('missing index')
        e.valid_snapshot(snap,b,METHOD)
        ret = e.retrieve_one(store,b,METHOD,vectors)
        dep = e.canonical_digest({'retrieval':ret,'question':b.private_manifest.question})
        ans = store.load(f'answers/{METHOD}/{b.private_manifest.question_id}.json',dep)
        if ans is None: raise RuntimeError('missing answer')
        judged = store.load(f'judge/{METHOD}/{b.private_manifest.question_id}.json',e.canonical_digest(ans))
        if judged is None: raise RuntimeError('missing judge')
        scores.append((b.private_manifest.question_type,judged['judge_score']))
        diagnostics.append(ret['diagnostics'])
    result = {'method':METHOD,'questions':len(bundles),'trial':1,
        'route_hit_rate':sum(d['route_hit'] for d in diagnostics)/len(bundles),
        'mean_supporting_session_recall':sum(d['supporting_session_recall'] for d in diagnostics)/len(bundles),
        'by_type':{abbr:sum(s for c,s in scores if c==cat)/sum(c==cat for c,_ in scores)
                   for abbr,cat in e.TYPES.items() if any(c==cat for c,_ in scores)},
        'overall':sum(s for _,s in scores)/len(scores)}
    e.immutable(store.root/'result.json',result)
    return result

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--axis',choices=['all','fixed_capacity','fixed_history'],default='fixed_capacity')
    p.add_argument('--phase',choices=['preflight','all','embed','build','retrieve','answer','judge','summarize'],default='preflight')
    p.add_argument('--key-file',type=Path); p.add_argument('--allow-api',action='store_true')
    p.add_argument('--api-concurrency',type=int,choices=[128],default=128)
    p.add_argument('--episode-workers',type=int,choices=range(1,65),default=64)
    p.add_argument('--cells',nargs='+',metavar='CELL',
                   help='Run only named matrix cells; useful when resuming after an isolated failure.')
    p.add_argument('--smoke-one',action='store_true',help='Separate first-question diagnostic; not formal results')
    args = p.parse_args()
    api = args.phase in ('all','embed','build','answer','judge')
    if api and not args.allow_api: p.error('API phases require --allow-api')
    e.run_jobs = run_jobs
    selected = select_cells(cells(args.axis), tuple(args.cells) if args.cells else None)
    if args.smoke_one: selected = selected[:1]
    with e.run_lock(OUT):
        stamp = e.datetime.now(e.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        log = e.JsonlEventLogger(OUT/'logs'/f'{stamp}.jsonl',run_id=stamp,mirror_to_stderr=True)
        keys = e.load_platform_keys() if api else None
        qids = None
        try:
            for label,h,n in selected:
                bundles,vectors,provenance = inputs(h)
                ids = [b.private_manifest.question_id for b in bundles]
                if qids is not None and ids != qids: raise RuntimeError('cross-length ID order mismatch')
                qids = ids
                if args.smoke_one: bundles = bundles[:1]
                root = OUT/('smoke-'+label if args.smoke_one else label)
                e.BASELINE = baseline(n)
                store = freeze(root,h,n,bundles,provenance,args.episode_workers)
                e.prepare(store,bundles,e.input_audit(bundles))
                log.emit({'event':'cell_preflight_passed','cell':label,'question_count':len(bundles),'entries':n,'vectors':len(vectors)})
                if args.phase == 'preflight': continue
                embedding_store = LocalStore(OUT/'shared_embeddings'/h, e.canonical_digest({'provenance':provenance,'encoder':e.asdict(e.BailianEmbeddingConfig(dimension=256))}))
                if args.phase in ('all','embed'):
                    with_cache = e.SQLiteCache(OUT/'shared_embeddings'/h/'cache.sqlite3')
                    try:
                        client = e.BailianEmbeddingClient(e.BailianEmbeddingConfig(dimension=256),
                            api_key=keys.bailian, cache=with_cache, event_sink=log.emit)
                        vectors = e.vectors(embedding_store,bundles,client,e.concurrency(128),128,log)
                    finally: with_cache.close()
                    if args.phase == 'embed': continue
                else:
                    vectors = e.vectors(embedding_store,bundles)
                phases = ('build','retrieve','answer','judge') if args.phase=='all' else (args.phase,)
                for phase in phases:
                    log.emit({'event':'phase_started','cell':label,'stage':phase})
                    cache = e.SQLiteCache(root/'cache'/METHOD/f'{phase}.sqlite3') if phase in ('build','answer','judge') else None
                    try:
                        chat = e.chat_client(keys,cache,e.concurrency(128),log,phase) if cache else None
                        if phase == 'build': e.build(store,bundles,METHOD,vectors,chat,e.concurrency(128),args.episode_workers,log)
                        elif phase == 'retrieve': run_jobs([(b.private_manifest.question_id,b) for b in bundles],args.episode_workers,
                            lambda job:e.retrieve_one(store,job[1],METHOD,vectors),log,'retrieve')
                        elif phase == 'answer': e.answer(store,bundles,METHOD,vectors,DATA,chat,128,log)
                        elif phase == 'judge': e.judge(store,bundles,METHOD,chat,128,log)
                        elif phase == 'summarize': report(store,bundles,vectors)
                    finally:
                        if cache: cache.close()
                    log.emit({'event':'phase_completed','cell':label,'stage':phase})
                if args.phase in ('all','judge','summarize'):
                    result = report(store,bundles,vectors)
                    log.emit({'event':'cell_completed','cell':label,'questions':result['questions']})
            log.emit({'event':'run_completed','stage':args.phase})
        except Exception as error:
            log.emit({'event':'run_failed','error_type':type(error).__name__})
            raise
        finally: log.close()

if __name__ == '__main__': main()
