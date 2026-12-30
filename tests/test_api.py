from unittest.mock import patch
from fastapi.testclient import TestClient
from src.api import app


def test_health():
    with patch('src.api.health_status', return_value={'status':'ok', 'chunk_count':3, 'neo4j':{'connected':True,'nodes':2,'relationships':1}}):
        with TestClient(app) as client:
            r = client.get('/health')
    assert r.status_code == 200 and r.json()['neo4j']['nodes'] == 2


def test_query_validation():
    with TestClient(app) as client:
        assert client.post('/query', json={'question':'  '}).status_code == 422
        assert client.post('/query', json={'question':'hi','mode':'bad'}).status_code == 422


def test_query_response():
    result = {'question':'问题', 'mode':'vector_only', 'answer':'回答 [1]', 'citations':[{'chunk_id':'a','source':'a.md','section':'s','score':0.5,'text':'内容'}], 'graph_paths':[], 'latency_ms':1.0}
    with patch('src.api.answer_question', return_value=result):
        with TestClient(app) as client:
            r = client.post('/query', json={'question':' 问题 ', 'mode':'vector_only', 'top_k':1})
    assert r.status_code == 200 and r.json() == result


def test_longest_alias_matching_and_degraded_graph():
    from src.pipeline import match_keywords, answer_question
    assert match_keywords('连续时间傅里叶变换与FT', {'连续时间傅里叶变换':'Fourier Transform', '傅里叶变换':'Fourier Transform', 'ft':'Fourier Transform'}, []) == ['Fourier Transform']
    hit = {'chunk_id':'x', 'source':'a', 'section':'b', 'score':1, 'text':'content'}
    with patch('src.pipeline.build_retriever') as build, patch('src.pipeline.graph_context', side_effect=ConnectionError('offline')):
        build.return_value = (type('R', (), {'retrieve': lambda *args, **kwargs: [__import__('src.retrieval.models', fromlist=['RetrievalResult']).RetrievalResult(**hit)]})(), type('C', (), {'chat':lambda *args, **kwargs:'回答 [1]'})())
        response = answer_question('问题', 'graphrag')
    assert response.graph_paths == [] and response.answer == '回答 [1]'
