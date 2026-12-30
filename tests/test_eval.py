from src.eval.run_eval import hit_at_k, all_sources_at_k, summarize


def test_retrieval_metrics():
    assert hit_at_k(['a', 'b'], ['x','a']) == 1
    assert hit_at_k(['a', 'b'], ['x']) == 0
    assert all_sources_at_k(['a', 'b'], ['a','b','c']) == 1
    assert all_sources_at_k(['a', 'b'], ['a']) == 0
    assert hit_at_k([], ['a']) is None


def test_summary_denominators():
    rows = [
        {'type':'multi_hop','expected_sources':['a','b'],'retrieved_sources':['a'],'graph_sources':['b'],'answer':'ok','accuracy':1,'latency_ms':10},
        {'type':'single_hop','expected_sources':['b'],'retrieved_sources':['x'],'graph_sources':[],'answer':'ok','accuracy':0,'latency_ms':20},
        {'type':'abstain','expected_sources':[],'retrieved_sources':['a'],'graph_sources':[],'answer':'ok','accuracy':1,'latency_ms':30},
    ]
    result = summarize(rows)
    assert result['hit_at_5'] == .5
    assert result['all_sources_at_5'] == 0
    assert result['all_sources_with_graph_at_5'] == 1
    assert result['accuracy'] == 2/3 and result['abstain_rate'] == 1
    assert result['latency_ms'] == 20



def test_graph_expansion_does_not_change_at_5():
    from src.eval.run_eval import summarize
    row = {'type':'multi_hop','expected_sources':['a','b'],'retrieved_sources':['a'],'expanded_sources':['a','b'],'graph_sources':[],'accuracy':1,'latency_ms':1,'answer':'ok'}
    result = summarize([row])
    assert result['all_sources_at_5'] == 0
    assert result['all_sources_with_expansion'] == 1
