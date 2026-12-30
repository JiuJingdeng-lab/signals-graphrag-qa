from pathlib import Path
from src.graph.schema import load_alias_map, normalize_entity, filter_valid_triples


def test_alias_normalization():
    aliases = load_alias_map(Path('data/aliases.csv'))
    for name in (' FT ', 'ctft', '傅里叶变换', ' FOURIER   transform '):
        assert normalize_entity(name, aliases) == 'Fourier Transform'
    assert normalize_entity('  New   Concept  ', aliases) == 'New Concept'


def test_invalid_triples_filtered(caplog):
    aliases = load_alias_map(Path('data/aliases.csv'))
    def entity(name, label='Concept'):
        return {'name': name, 'label': label}
    records = [
        {'head': entity('FT', 'Transform'), 'relation': 'DEPENDS_ON', 'tail': entity('信号')},
        {'head': entity('A'), 'relation': 'BAD', 'tail': entity('B')},
        {'head': entity('A', 'Wrong'), 'relation': 'HAS_PROPERTY', 'tail': entity('B')},
        {'head': entity('FT'), 'relation': 'HAS_PROPERTY', 'tail': entity('傅里叶变换')},
        {'head': entity('  '), 'relation': 'DEPENDS_ON', 'tail': entity('B')},
    ]
    valid = filter_valid_triples(records, aliases)
    assert len(valid) == 1 and valid[0].head.name == 'Fourier Transform'
    assert '4' in caplog.text


def test_extractor_filters_phrase_and_mislabeled_transform():
    import json
    from src.graph.extractor import Extractor
    class Client:
        def chat(self, *args, **kwargs):
            return json.dumps({'triples': [
                {'head': {'name': '连续信号', 'label': 'Concept'}, 'relation': 'DEPENDS_ON', 'tail': {'name': '以自变量取值分类', 'label': 'Transform'}},
                {'head': {'name': '连续信号', 'label': 'Concept'}, 'relation': 'CONTRASTS_WITH', 'tail': {'name': '离散信号', 'label': 'Concept'}},
                {'head': {'name': '物质的运动形式或状态的变化', 'label': 'Concept'}, 'relation': 'DEPENDS_ON', 'tail': {'name': '信号', 'label': 'Concept'}},
                {'head': {'name': '信号', 'label': 'Transform'}, 'relation': 'HAS_PROPERTY', 'tail': {'name': '线性', 'label': 'Property'}},
            ]}, ensure_ascii=False)
    extractor = Extractor(Client(), {})
    result = extractor.extract([{'text':'x', 'source':'a', 'section':'b', 'chunk_id':'c'}])
    assert len(result) == 1 and result[0].relation == 'CONTRASTS_WITH'
    assert extractor.filtered_count == 3


def test_source_selection_is_exact_and_supports_sections():
    from src.graph.cli import select_chunks
    chunks = [{'source':'ch1/a.md','section':'One'}, {'source':'ch1/a.md','section':'Two'}, {'source':'ch10/a.md','section':'One'}]
    assert [c['section'] for c in select_chunks(chunks, 'ch1/a.md#Two,ch10')] == ['Two', 'One']
    assert len(list(select_chunks(chunks, 'ch1'))) == 2


def test_graph_paths_deduplicated():
    from src.graph.store import unique_path_lines
    assert unique_path_lines(['A -> B', 'A -> B', 'B -> C']) == ['A -> B', 'B -> C']


def test_graph_evidence_expansion_skips_existing_and_unknown(monkeypatch):
    from src.pipeline import expand_graph_citations
    from src.retrieval.models import RetrievalResult
    existing = [RetrievalResult(chunk_id='old', source='a', section='s', text='existing', score=.7)]
    chunks = [{'chunk_id':'old','source':'a','section':'s','text':'existing'}, {'chunk_id':'new','source':'b','section':'线性性质','text':'傅里叶线性 $$x+y$$'}, {'chunk_id':'other','source':'c','section':'other','text':'other'}]
    result = expand_graph_citations('傅里叶线性', existing, ['old','missing','other','new','new'], chunks, limit=1)
    assert [c.chunk_id for c in result] == ['old','new']
    assert result[1].text == '傅里叶线性 $$x+y$$'
