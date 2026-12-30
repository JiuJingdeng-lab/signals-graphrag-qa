"""Minimal local Streamlit demo; run from the project root."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import streamlit as st
from src.api import health_status
from src.pipeline import answer_question

st.set_page_config(page_title='信号与系统问答', layout='centered')
st.title('信号与系统问答')
with st.sidebar:
    mode = st.selectbox('检索模式', ['graphrag', 'vector_only', 'hybrid_rrf', 'hybrid_rerank'])
    top_k = st.slider('引用数量', 1, 8, 5)
    try:
        health = health_status()
        st.write(f"切块数：{health['chunk_count']}")
        st.write('Neo4j：' + ('已连接' if health['neo4j']['connected'] else '不可用'))
    except Exception:
        st.write('状态暂不可用')
with st.form('question'):
    question = st.text_input('请输入问题')
    submitted = st.form_submit_button('查询')
if submitted:
    if not question.strip():
        st.warning('请输入问题。')
    else:
        try:
            with st.spinner('正在检索和生成回答…'):
                result = answer_question(question, mode, top_k)
            st.subheader('回答')
            st.write(result.answer)
            st.caption(f'耗时：{result.latency_ms:.0f} ms')
            with st.expander('引用来源卡片'):
                for i, item in enumerate(result.citations, 1):
                    st.markdown(f'**[{i}] {item.source} · {item.section}**')
                    st.caption(f'score: {item.score:.4f}')
                    st.text(item.text)
            with st.expander('知识图谱路径'):
                for path in result.graph_paths:
                    st.write(path)
                if not result.graph_paths:
                    st.write('无可用路径')
        except Exception:
            st.error('查询失败，请检查服务配置和连接。')
