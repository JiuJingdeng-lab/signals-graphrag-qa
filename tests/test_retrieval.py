from src.retrieval.bm25 import tokenize, BM25Index
from src.retrieval.retriever import RetrievalResult, reciprocal_rank_fusion


def test_tokenize_mixed():
    tokens = tokenize('收敛域 H(s) ROC Dirichlet')
    assert {'收', '敛', '收敛', '敛域', 'h(s)', 'roc', 'dirichlet'} <= set(tokens)


def test_rrf_combines_rankings():
    def item(id):
        return RetrievalResult(chunk_id=id, source='a', section='s', text=id, score=0)
    result = reciprocal_rank_fusion([[item('a'), item('shared')], [item('b'), item('shared')]])
    assert result[0].chunk_id == 'shared'
    assert result[0].score == 2 / 62


def test_bm25_finds_exact_keyword():
    docs = [dict(chunk_id=str(i), source='a', section='', text=t) for i, t in enumerate(['傅里叶变换', '收敛域 ROC 稳定性', '帕斯瓦尔等式'])]
    hits = BM25Index(docs).search('收敛域 ROC', 2)
    assert hits[0].chunk_id == '1'
