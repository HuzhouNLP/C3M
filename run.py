"""Configuration-driven entry point for the anonymous C3M source release."""
import argparse
import json
import os
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parent

def load_config(path):
    path = Path(path).resolve()
    c = json.loads(path.read_text())
    if c.get('models',{}).get('embedding',{}).get('model') != 'qwen3-vl-embedding':
        raise ValueError('This protocol requires qwen3-vl-embedding (256 dimensions)')
    if c['experiment'] not in ('main', 'ablation'):
        raise ValueError('experiment must be main or ablation')
    for name in ('dataset_root', 'output_root', 'manifest_root', 'embedding_source_root'):
        if c.get(name):
            p = Path(c[name]).expanduser()
            c[name] = str((path.parent / p).resolve() if not p.is_absolute() else p.resolve())
    data, output = Path(c['dataset_root']), Path(c['output_root'])
    if data == output or data in output.parents or output in data.parents:
        raise ValueError('Dataset and output directories must be separate')
    if output == ROOT or output in ROOT.parents or (ROOT in output.parents and not output.is_relative_to(ROOT/'outputs')):
        raise ValueError('Within the release, outputs must be under outputs/')
    return c

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True, type=Path)
    p.add_argument('--phase', default='preflight')
    p.add_argument('--allow-api', action='store_true')
    p.add_argument('--check-config', action='store_true', help='Validate settings without data access or API calls')
    args = p.parse_args()
    c = load_config(args.config)
    experiment = c['experiment']
    model = c['models']
    env = {'C3M_CHAT_BASE_URL':model['judge']['base_url'],
           'C3M_CHAT_ALTERNATE_BASE_URL':model['judge'].get('alternate_base_url',model['judge']['base_url']),
           'C3M_JUDGE_MODEL':model['judge']['model'],
           'C3M_JUDGE_FALLBACK_MODEL':model['judge'].get('fallback_model',model['judge']['model']),
           'C3M_EMBEDDING_BASE_URL':model['embedding']['base_url'],
           'C3M_DATASET_ROOT':c['dataset_root'], 'C3M_OUTPUT_ROOT':c['output_root']}
    if c.get('manifest_root'):env['C3M_MANIFEST_ROOT']=c['manifest_root']
    if experiment=='ablation' and model['execution'] != model['judge']:
        raise ValueError('The development ablation protocol uses the same execution and judge routes')
    if args.check_config:
        print(json.dumps({'experiment':experiment,'config_valid':True,'api_called':False}))
        return
    api_phases={'all','embed','build','answer','judge'} | ({'retrieve'} if experiment=='main' else set())
    if args.phase in api_phases and not args.allow_api:
        p.error('API stages require explicit --allow-api')
    routes=['embedding'] if args.phase=='embed' else ['judge'] if args.phase=='judge' else ['execution']
    if args.phase=='all':routes=['execution','judge','embedding']
    if args.phase in api_phases:
        for role in routes:
            route=model[role]
            if 'example.invalid' in route['base_url']:
                p.error(f'Configure models.{role}.base_url before API execution')
            if not os.environ.get(route['api_key_env']):
                p.error(f'Set environment variable {route["api_key_env"]}')
    env.update({'C3M_CHAT_API_KEY':os.environ.get(model['judge']['api_key_env'],''),
                'C3M_EXECUTION_API_KEY':os.environ.get(model['execution']['api_key_env'],''),
                'C3M_EMBEDDING_API_KEY':os.environ.get(model['embedding']['api_key_env'],'')})
    os.environ.update(env)
    work=ROOT/'experiments'/experiment
    sys.path.insert(0,str(work))
    if experiment=='main':
        from runner import engine
        route=model['execution']
        argv=['--phase',args.phase,'--dataset-root',c['dataset_root'],'--output-root',c['output_root'],
              '--execution-model',route['model'],'--execution-base-url',route['base_url'],
              '--execution-key-label','bailian' if route.get('streamed',False) else 'poixe',
              '--methods',','.join(c['methods']),'--horizons',','.join(c['horizons'])]
        for name in ('fallback_model','alternate_base_url','retry_route_policy'):
            if route.get(name):argv+=['--execution-'+name.replace('_','-'),route[name]]
        for name,value in c.get('workers',{}).items():argv+=['--'+name.replace('_','-'),str(value)]
        if c.get('embedding_source_root'):argv+=['--embedding-source-root',c['embedding_source_root']]
        if args.allow_api:argv+=['--allow-api']
        engine.main(argv)
    else:
        sys.argv=[str(work/'run_c3m_ablations.py'),'--phase',args.phase,'--axis',c.get('axis','all')]
        if c.get('cells'):sys.argv+=['--cells',*c['cells']]
        if args.allow_api:sys.argv+=['--allow-api']
        runpy.run_path(str(work/'run_c3m_ablations.py'),run_name='__main__')

if __name__=='__main__':main()
