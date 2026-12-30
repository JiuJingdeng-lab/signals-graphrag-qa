"""Extract source-backed graph triples using cached JSON-mode chat."""
import json
import logging
import re
from itertools import islice
from .schema import filter_valid_triples

log = logging.getLogger(__name__)
SYSTEM = '''你是信号与系统课程的严谨知识抽取器。只根据当前文本提取明确表达、可确认的关系，禁止推断和编造。输出 JSON 对象 {"triples":[{"head":{"name":"术语","label":"Concept"},"relation":"CONTRASTS_WITH","tail":{"name":"术语","label":"Concept"}}]}。
实体名必须是简洁的信号与系统名词术语、数学变换、性质或具名公式/定理，通常 2~20 个字符。不要把定义长句、纯文字解释、以……分类、通过……、其他介词短语、数值范围或数学区间作为实体。无法确定时不抽取。
标签：Concept 为信号及其他核心概念；Transform 仅为数学变换，例如傅里叶变换、傅里叶级数、拉普拉斯变换、Z变换；Property 仅为系统或变换的性质或约束，如线性、时不变、因果性、稳定性、收敛域；System 仅为系统类型；Formula 仅为具名公式或定理，如帕斯瓦尔等式、采样定理。不要把分类标准或普通信号标为 Transform。
关系方向与语义：CONTRASTS_WITH 仅用于明确对立或常混淆的成对概念，例如连续信号与离散信号；SPECIAL_CASE_OF 表示头实体是尾实体的特例，如 Fourier Transform 为 Laplace Transform 的特例；HAS_PROPERTY 表示系统或变换具有性质/约束，如 Laplace Transform 具有 ROC；DETERMINES 表示头实体决定或判别尾实体，如 ROC 判别稳定性；DEPENDS_ON 仅表示头实体的定义、计算或分析依赖尾实体，如卷积依赖冲激响应。禁止将定义、分类或相关性泛化成 DEPENDS_ON。
尽可能完整提取当前文本中明确表达的所有高质量关系（每段通常 0~5 条，不要只抽 1 条）。不要抽取同义反复（如“线性性质 DETERMINES 线性”）。
正例1（多关系）：文本“因果序列与反因果序列的z变换收敛域不同，双边z变换存在收敛域，拉氏变换在虚轴收敛时退化为傅里叶变换。” -> {"triples":[{"head":{"name":"因果序列","label":"Concept"},"relation":"CONTRASTS_WITH","tail":{"name":"反因果序列","label":"Concept"}},{"head":{"name":"z变换","label":"Transform"},"relation":"HAS_PROPERTY","tail":{"name":"收敛域","label":"Property"}},{"head":{"name":"傅里叶变换","label":"Transform"},"relation":"SPECIAL_CASE_OF","tail":{"name":"拉普拉斯变换","label":"Transform"}}]}
正例2：文本“线性时不变系统具有稳定性，其稳定性由冲激响应决定。” -> {"triples":[{"head":{"name":"线性时不变系统","label":"System"},"relation":"HAS_PROPERTY","tail":{"name":"稳定性","label":"Property"}},{"head":{"name":"冲激响应","label":"Concept"},"relation":"DETERMINES","tail":{"name":"稳定性","label":"Property"}}]}
反例：文本“以自变量取值分类：连续信号、离散信号”，不要把“以自变量取值分类”抽成实体，也不能声称连续信号依赖该分类标准。
若 chunk 没有明确、高质量的概念关系，返回 {"triples": []}，宁缺毋滥。只输出 JSON。'''


def _plausible(entity):
    name = entity.name
    if not (2 <= len(name) <= (60 if re.fullmatch(r'[A-Za-z0-9\s-]+', name) else 20)):
        return False
    if re.search(r'[。！？,，;；:：=<>]|[∞∈]|(?:以.*分类|通过)', name) or (len(name) > 8 and '的' in name and ('或' in name or '和' in name or name.count('的') >= 2)):
        return False
    if re.match(r'^(?:以|通过|对于|根据|当|若|使|由于|所有)', name):
        return False
    lower = name.casefold()
    if entity.label == 'Transform' and not (re.search(r'变换|傅里叶级数', name) or re.search(r'\b(transform|fourier series|ft|ctft|dtft|fs|ctfs|dtfs|lt|zt)\b', lower)):
        return False
    if entity.label == 'System' and not (re.search(r'系统', name) or 'system' in lower or lower == 'lti'):
        return False
    if entity.label == 'Formula' and not (re.search(r'公式|等式|定理|方程', name) or re.search(r'formula|equation|theorem|identity|parseval', lower)):
        return False
    return True


def _plausible_triple(triple):
    if not (_plausible(triple.head) and _plausible(triple.tail)):
        return False
    if triple.relation == 'HAS_PROPERTY' and triple.tail.label != 'Property':
        return False
    return True


class Extractor:
    def __init__(self, client, alias_map):
        self.client, self.alias_map = client, alias_map
        self.filtered_count = 0

    def extract(self, chunks, limit=None):
        if limit is not None and limit < 0:
            raise ValueError('limit must be non-negative')
        self.filtered_count = 0
        triples = []
        for chunk in islice(chunks, limit):
            response = self.client.chat([{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': chunk['text']}], json_mode=True)
            try:
                obj = json.loads(response)
                raw = obj['triples']
                if not isinstance(raw, list):
                    raise ValueError('triples is not an array')
            except (ValueError, KeyError, TypeError):
                log.warning('Invalid JSON or triples payload for chunk %s; skipped', chunk['chunk_id'])
                continue
            schema_valid = filter_valid_triples(raw, self.alias_map)
            valid = [t for t in schema_valid if _plausible_triple(t)]
            rejected = len(raw) - len(valid)
            self.filtered_count += rejected
            if len(schema_valid) != len(valid):
                log.warning('Filtered %d implausible triple(s) for chunk %s', len(schema_valid) - len(valid), chunk['chunk_id'])
            for triple in valid:
                triple.source = chunk['source']
                triple.section = chunk['section']
                triple.chunk_id = chunk['chunk_id']
            triples.extend(valid)
        return triples
