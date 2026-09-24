"""Offline portability, data validation, and pipeline checks."""
import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
ROOT=Path(__file__).resolve().parents[1]

class ReleaseTests(unittest.TestCase):
    def run_python(self,*args):
        r=subprocess.run([sys.executable,*map(str,args)],cwd='/tmp',env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'},capture_output=True,text=True)
        self.assertEqual(r.returncode,0,r.stdout[-1000:]+'\n'+r.stderr[-3000:])
        return r
    def test_syntax(self):
        for p in ROOT.rglob('*.py'):ast.parse(p.read_text(),filename=str(p))
    def test_configs(self):
        for name in ('main_qwen','main_gpt','ablation'):
            self.run_python(ROOT/'run.py','--config',ROOT/f'configs/{name}.json','--check-config')
    def test_pipeline_and_resume(self):
        for kind in ('main','ablation'):self.run_python(ROOT/'tests/offline_pipeline.py',kind)
    def test_external_data_preflight(self):
        cats=['information_extraction','multi_session_reasoning','temporal_reasoning','knowledge_update','answer_refusal']
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); data=root/'dataset'; data.mkdir();(data/'release_images').mkdir(); manifests=root/'manifests';manifests.mkdir()
            rows=[];splits={}
            for split,counts in [('main',[61,35,48,29,22]),('dev',[11,6,8,5,4])]:
                ids=[]
                for cat,n in zip(cats,counts):
                    for i in range(n):
                        q=f'{split}_{cat}_{i}';ids.append(q)
                        rows.append({'question_id':q,'question_type':cat,'question':'Synthetic test question','answer':'blue','haystack_sessions':[[{'role':'user','content':'A blue cup.'}]],'haystack_dates':['2025-01-01'],'haystack_session_ids':['s1'],'answer_session_ids':['s1']})
                splits[split]=ids
            (data/'agent_subset_195.json').write_text(json.dumps({'question_ids':splits['main'],'n_questions':195}))
            for h in ('32k','64k','128k'):
                (data/f'dataset_{h}.json').write_text(json.dumps(rows))
                (manifests/f'dev34_{h}_horizon_v0.1.json').write_text(json.dumps({'horizon':h,'question_ids':splits['dev'],'question_count':34}))
            for name in ('main_qwen','main_gpt','ablation'):
                cfg=json.loads((ROOT/f'configs/{name}.json').read_text());cfg.update(dataset_root=str(data),output_root=str(root/name),manifest_root=str(manifests))
                conf=root/f'{name}.json';conf.write_text(json.dumps(cfg))
                self.run_python(ROOT/'run.py','--config',conf,'--phase','preflight')
                frozen=list((root/name).rglob('run_config.private.json'))
                self.assertEqual(len(frozen),8 if name=='ablation' else 3)
                self.assertFalse(list((root/name).rglob('answers')))
if __name__=='__main__':unittest.main()
