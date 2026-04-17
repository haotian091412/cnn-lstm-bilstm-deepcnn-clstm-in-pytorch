# coding=utf-8
# @Author : Analysis Tool
# @Datetime : 2024
# @File : misclassification_analysis.py
# @Description : Streamlit page for misclassification analysis

import streamlit as st
import json
import os
import numpy as np
import pandas as pd
import plotly.figure_factory as ff
import plotly.express as px
from pathlib import Path

st.set_page_config(
    page_title="误分类分析",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

DATA_FILE = Path(__file__).parent / "data" / "predictions.json"

@st.cache_data
def load_data():
    """Load prediction data from JSON file"""
    if not DATA_FILE.exists():
        st.error(f"数据文件不存在: {DATA_FILE}")
        return None
    with open(DATA_FILE, 'r', encoding='utf-8') as f:
        return json.load(f)

def get_model_by_category(data, category):
    """Get models by category"""
    if category == "全部":
        return list(data["models"].keys())
    return data["model_categories"].get(category, [])

def create_confusion_matrix_heatmap(confusion_matrix, label_names, selected_true=None, selected_pred=None):
    """Create confusion matrix heatmap with plotly"""
    cm = np.array(confusion_matrix)
    labels = [label_names.get(str(i), f"Class {i}") for i in range(len(cm))]
    
    z = cm
    x = labels
    y = labels
    
    z_text = [[str(int(val)) for val in row] for row in z]
    
    fig = ff.create_annotated_heatmap(
        z,
        x=x,
        y=y,
        annotation_text=z_text,
        colorscale='Blues',
        showscale=True,
        hoverongaps=False,
    )
    
    fig.update_layout(
        title={
            'text': "混淆矩阵 (Confusion Matrix)",
            'y': 0.95,
            'x': 0.5,
            'xanchor': 'center',
            'yanchor': 'top'
        },
        xaxis_title="预测标签 (Predicted Label)",
        yaxis_title="真实标签 (True Label)",
        xaxis=dict(side='bottom'),
        yaxis=dict(autorange='reversed'),
        height=500,
    )
    
    if selected_true is not None and selected_pred is not None:
        fig.add_shape(
            type="rect",
            x0=selected_pred - 0.5,
            x1=selected_pred + 0.5,
            y0=selected_true - 0.5,
            y1=selected_true + 0.5,
            line=dict(color="red", width=3),
            fillcolor="rgba(255, 0, 0, 0.2)",
        )
    
    return fig

def filter_misclassified_samples(predictions, true_label=None, pred_label=None):
    """Filter misclassified samples"""
    misclassified = [p for p in predictions if not p["is_correct"]]
    
    if true_label is not None:
        misclassified = [p for p in misclassified if p["true_label"] == true_label]
    
    if pred_label is not None:
        misclassified = [p for p in misclassified if p["pred_label"] == pred_label]
    
    return misclassified

def main():
    st.title("📊 深度学习模型误分类分析")
    st.markdown("---")
    
    data = load_data()
    if data is None:
        st.warning("请先生成预测数据，运行: python analysis/generate_predictions.py")
        return
    
    with st.sidebar:
        st.header("🔍 筛选条件")
        
        categories = ["全部"] + list(data["model_categories"].keys())
        selected_category = st.selectbox(
            "选择模型类别",
            categories,
            index=0
        )
        
        available_models = get_model_by_category(data, selected_category)
        selected_model = st.selectbox(
            "选择具体模型",
            available_models,
            index=0 if available_models else None
        )
        
        st.markdown("---")
        st.header("📈 模型信息")
        if selected_model and selected_model in data["models"]:
            model_info = data["models"][selected_model]
            st.metric("准确率", f"{model_info['accuracy']:.2%}")
            st.metric("总样本数", model_info['total_samples'])
            st.metric("正确预测", model_info['correct_samples'])
            st.metric("错误预测", model_info['total_samples'] - model_info['correct_samples'])
    
    if not selected_model or selected_model not in data["models"]:
        st.info("请从侧边栏选择一个模型")
        return
    
    model_data = data["models"][selected_model]
    label_mapping = data["label_mapping"]
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📍 混淆矩阵")
        st.markdown("点击热力图中的格子查看对应的错误样本")
        
        cm = model_data["confusion_matrix"]
        labels = list(label_mapping.values())
        
        fig = create_confusion_matrix_heatmap(cm, label_mapping)
        
        click_events = st.plotly_chart(
            fig, 
            use_container_width=True,
            key="confusion_matrix",
            on_select="rerun"
        )
        
        selection = st.session_state.get('confusion_matrix_selection', None)
        selected_true = None
        selected_pred = None
        
        if click_events and 'selection' in click_events:
            sel = click_events['selection']
            if sel and 'points' in sel and len(sel['points']) > 0:
                point = sel['points'][0]
                if 'x' in point and 'y' in point:
                    x_val = point['x']
                    y_val = point['y']
                    
                    label_to_idx = {v: k for k, v in label_mapping.items()}
                    selected_pred = label_to_idx.get(x_val)
                    selected_true = label_to_idx.get(y_val)
                    
                    st.session_state['selected_true'] = selected_true
                    st.session_state['selected_pred'] = selected_pred
        
        if 'selected_true' in st.session_state and 'selected_pred' in st.session_state:
            selected_true = st.session_state['selected_true']
            selected_pred = st.session_state['selected_pred']
            
            if selected_true != selected_pred:
                st.info(f"已选择: 真实标签='{label_mapping[str(selected_true)]}' → 预测标签='{label_mapping[str(selected_pred)]}'")
            else:
                st.info(f"已选择: 真实标签='{label_mapping[str(selected_true)]}' → 预测标签='{label_mapping[str(selected_pred)]}' (正确分类)")
        
        st.markdown("### 📋 快速选择")
        col_a, col_b = st.columns(2)
        with col_a:
            quick_true = st.selectbox(
                "真实标签",
                ["全部"] + list(label_mapping.values()),
                key="quick_true"
            )
        with col_b:
            quick_pred = st.selectbox(
                "预测标签",
                ["全部"] + list(label_mapping.values()),
                key="quick_pred"
            )
        
        if quick_true != "全部":
            label_to_idx = {v: k for k, v in label_mapping.items()}
            selected_true = label_to_idx[quick_true]
        if quick_pred != "全部":
            label_to_idx = {v: k for k, v in label_mapping.items()}
            selected_pred = label_to_idx[quick_pred]
    
    with col2:
        st.subheader("❌ 错误样本详情")
        
        if selected_true is not None and selected_pred is not None:
            samples = filter_misclassified_samples(
                model_data["predictions"],
                true_label=selected_true,
                pred_label=selected_pred
            )
            st.markdown(f"**找到 {len(samples)} 个错误样本**")
        else:
            samples = filter_misclassified_samples(model_data["predictions"])
            st.markdown(f"**共 {len(samples)} 个错误样本**")
        
        if not samples:
            st.success("没有找到错误样本！")
        else:
            df = pd.DataFrame(samples)
            display_df = df[['id', 'text', 'true_label_name', 'pred_label_name']]
            display_df.columns = ['样本ID', '原始文本', '真实标签', '预测标签']
            
            st.dataframe(
                display_df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "原始文本": st.column_config.TextColumn(
                        "原始文本",
                        width="large",
                    ),
                    "真实标签": st.column_config.TextColumn(
                        "真实标签",
                        width="small",
                    ),
                    "预测标签": st.column_config.TextColumn(
                        "预测标签",
                        width="small",
                    ),
                }
            )
            
            st.markdown("---")
            st.subheader("🔍 查看详细样本")
            
            sample_ids = [f"ID: {s['id']} - {s['true_label_name']} → {s['pred_label_name']}" for s in samples]
            if sample_ids:
                selected_sample_idx = st.selectbox(
                    "选择样本查看详情",
                    range(len(sample_ids)),
                    format_func=lambda x: sample_ids[x],
                    key="sample_selector"
                )
                
                if selected_sample_idx is not None:
                    sample = samples[selected_sample_idx]
                    
                    st.markdown("### 📝 样本详情")
                    
                    col_info1, col_info2, col_info3 = st.columns(3)
                    
                    with col_info1:
                        st.metric("样本ID", sample['id'])
                    
                    with col_info2:
                        st.metric("真实标签", sample['true_label_name'])
                    
                    with col_info3:
                        st.metric("预测标签", sample['pred_label_name'])
                    
                    st.markdown("#### 📄 原始文本")
                    st.info(sample['text'])
                    
                    if sample['true_label_name'] == 'negative' and sample['pred_label_name'] == 'positive':
                        st.warning("⚠️ 分析: 负面情感被错误预测为正面情感")
                        st.markdown("""
                        **可能原因:**
                        - 文本中可能包含正面词汇但整体情感为负面
                        - 模型未能捕捉到否定词或转折词
                        - 训练数据中类似模式的样本不足
                        """)
                    elif sample['true_label_name'] == 'positive' and sample['pred_label_name'] == 'negative':
                        st.warning("⚠️ 分析: 正面情感被错误预测为负面情感")
                        st.markdown("""
                        **可能原因:**
                        - 文本中可能包含负面词汇但整体情感为正面
                        - 模型未能正确理解讽刺或反语
                        - 复杂的句式结构导致模型误解
                        """)
    
    st.markdown("---")
    st.subheader("📊 错误分布统计")
    
    col_stats1, col_stats2 = st.columns(2)
    
    with col_stats1:
        st.markdown("#### 按真实标签的错误分布")
        true_error_counts = {}
        for label_name in label_mapping.values():
            label_to_idx = {v: k for k, v in label_mapping.items()}
            label_idx = label_to_idx[label_name]
            count = len([s for s in samples if s['true_label_name'] == label_name])
            true_error_counts[label_name] = count
        
        true_error_df = pd.DataFrame({
            '标签': list(true_error_counts.keys()),
            '错误数量': list(true_error_counts.values())
        })
        
        fig_true = px.bar(
            true_error_df,
            x='标签',
            y='错误数量',
            color='标签',
            title='各真实标签的错误数量',
            text='错误数量'
        )
        st.plotly_chart(fig_true, use_container_width=True)
    
    with col_stats2:
        st.markdown("#### 按预测标签的错误分布")
        pred_error_counts = {}
        for label_name in label_mapping.values():
            count = len([s for s in samples if s['pred_label_name'] == label_name])
            pred_error_counts[label_name] = count
        
        pred_error_df = pd.DataFrame({
            '标签': list(pred_error_counts.keys()),
            '错误数量': list(pred_error_counts.values())
        })
        
        fig_pred = px.bar(
            pred_error_df,
            x='标签',
            y='错误数量',
            color='标签',
            title='各预测标签的错误数量',
            text='错误数量'
        )
        st.plotly_chart(fig_pred, use_container_width=True)

if __name__ == "__main__":
    main()
