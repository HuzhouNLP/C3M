"""Synthetic test only: no benchmark data or network requests."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
kind=sys.argv[1]
sys.path.insert(0,str(ROOT/'experiments'/kind))
from runner import engine as e
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp);(root/'release_images').mkdir()
    item={'question_id':'synthetic_question','question_type':'information_extraction',
          'question':'What color is the cup?','answer':'blue',
          'haystack_sessions':[[{'role':'user','content':'My cup is blue.'}]],
          'haystack_session_ids':['synthetic_session'],'haystack_dates':['2025-01-01'],
          'answer_session_ids':['synthetic_session']}
    clean,private=e.adapt_item(item,dataset_root=root,horizon='32k')
    bundle=e.EpisodeBundle(e.build_raw_episode(clean),private,item)
    vec={n.node_id:tuple([1.0]+[0.0]*255) for n in bundle.raw_episode.nodes}
    vec[bundle.raw_episode.episode_ref]=tuple([1.0]+[0.0]*255)
    store=e.Artifacts(root/'out','test'); logger=e.JsonlEventLogger(root/'events.jsonl',run_id='test',mirror_to_stderr=False)
    models=[e.build_plan(e.parser().parse_args([]))] if kind=='main' else []
    class Chat:
        calls=0
        def complete_one(self,value,*,stage):
            self.calls+=1
            text='{"action":"ADD","candidate":0,"memory":"The cup is blue."}'
            if stage.startswith('answer'):text='blue'
            if stage.startswith('judge'):text='{"answer_score":1}'
            return SimpleNamespace(text=text,cache_hit=False,usage={},actual_model='synthetic',actual_base_url='https://example.invalid/v1')
    chat=Chat();m='c3m-prospective-index'
    try:
        e.build(store,[bundle],m,vec,chat,e.concurrency(1),1,logger,*models)
        e.retrieve_one(store,bundle,m,vec,chat,*models)
        e.answer(store,[bundle],m,vec,root,chat,1,logger,*models)
        e.judge(store,[bundle],m,chat,1,logger,*models)
        count=chat.calls
        e.answer(store,[bundle],m,vec,root,chat,1,logger,*models)
        e.judge(store,[bundle],m,chat,1,logger,*models)
        assert chat.calls==count,'Resume called API for completed work'
        score=json.loads(next((root/'out/judge'/m).glob('*.json')).read_text())['data']['judge_score']
        assert score==1
    finally:logger.close()
print(kind, 'synthetic build/retrieve/answer/judge and resume passed')
# Exercise the ablation launcher's fresh-embedding path as well as its core engine.
if kind=='ablation':
    from unittest.mock import patch
    import c3m_ablation_engine as a
    with tempfile.TemporaryDirectory() as tmp:
        class Embeddings:
            def __init__(self,*args,**kwargs):pass
            def embed_many(self,jobs,**kwargs):
                return [SimpleNamespace(request_id=j.request_id,vector=tuple([1.0]+[0.0]*255)) for j in jobs]
        with patch.object(a,'OUT',Path(tmp)/'runs'), patch.object(a,'inputs',return_value=([bundle],{}, {'test':'synthetic'})), patch.object(e,'BailianEmbeddingClient',Embeddings), patch.object(e,'chat_client',return_value=Chat()), patch.object(sys,'argv',['run','--phase','all','--cells','h32k-c1','--allow-api']):
            a.main()
        assert (Path(tmp)/'runs/h32k-c1/result.json').exists()
        assert list((Path(tmp)/'runs/shared_embeddings/32k/embeddings').glob('*.json'))
    print('ablation fresh embedding and matrix launcher passed')
# Configured aliases/endpoints must not be replaced by hidden provider defaults.
from c3m.api import CachedPoixeChat
with tempfile.TemporaryDirectory() as tmp:
    cache=e.SQLiteCache(Path(tmp)/'cache.sqlite3')
    try:
        opts={'base_url':'https://execution.example.invalid/v1'} if kind=='main' else {}
        transport=CachedPoixeChat(model='configured-model',fallback_model='configured-fallback',
            api_key='synthetic-test-key',cache=cache,retry_route_policy='four-route',alternate_base_url=None,**opts)
        assert transport.fallback_model=='configured-fallback'
        routes=[transport._client_for_attempt('synthetic_request')[0] for _ in range(4)]
        assert all(r is not None for r in routes)
        assert [r.config.model for r in routes]==['configured-model','configured-model','configured-fallback','configured-fallback']
        if kind=='main': assert all(r.config.base_url=='https://execution.example.invalid/v1' for r in routes)
    finally:cache.close()
print(kind,'configured routes and missing-alternate retry passed')
