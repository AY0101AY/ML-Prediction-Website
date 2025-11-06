import streamlit as st
import numpy as np
import pandas as pd
from PIL import Image
import joblib
import shap
import matplotlib.pyplot as plt
import copy
from catboost import CatBoostClassifier

# =============================================================================
# 配置和常量
# =============================================================================
# 文件路径配置, 上传到github改为：FILEPATH = './' # 表示当前路径
# FILEPATH = '/Users/zhanglei/Documents/ROI-BIO/FHC331/website_project/'
FILEPATH = './'

# 特征映射配置
KEY_MAPPING = {
    "Age (35-75 years):": "Age",
    "Sex:": "Sex",
    "BMI (15.7-74.0 Kg/m²):": "BMI",
    "Alcohol drinker status:": "Alcohol",
    "ApoA (0.3-2.75 g/L):": "ApoA",
    "HDL-C (0.25-4.50 mmol/L):": "HDL-C",
    "Cholesterol (1.3-13.5 mmol/L):": "Cholesterol",
    "Arm fat mass (left) (0.05-16.0 Kg):": "Arm fat mass (left)",
    "Glycated haemoglobin (HbA1c) (13.5-325.0 mmol/mol):": "HbA1c",
    "Hip circumference (27-200 cm):": "Hip circumference",
    "IRF (Immature reticulocyte fraction) (0-1 ratio):": "IRF",
    "LSIDI (Long-standing illness, disability or infirmity):": "LSIDI",
    "Trunk fat mass: (0.5-60.0 Kg)": "Trunk fat mass",
    "Usual walking pace": "Usual walking pace"
}

# 分类变量数值映射
VALUE_MAPPING = {
    "Sex": {"Female": 0, "Male": 1},
    "Alcohol": {"Never": 0, "Previous": 1, "Current": 2},
    "Usual walking pace": {"Slow pace": 1, "Steady average pace": 2, "Brisk pace": 3},
    "LSIDI": {"Yes": 1, "No": 0}
}

# 特征顺序
FEATURES_ORDER = [
    'Age', 'Alcohol', 'ApoA', 'Arm fat mass (left)', 'BMI', 'Cholesterol',
    'HDL-C', 'HbA1c', 'Hip circumference', 'IRF', 'LSIDI', 'Sex',
    'Trunk fat mass', 'Usual walking pace'
]

# 特征范围定义
FEAS_RANGE = {
    "Age (35-75 years):": {"min": 35.0, "max": 75.0, 'value': 58.0, "step": 1.0},
    "Sex:": {"options": ["Male", "Female"], "index": 0},
    "BMI (15.7-74.0 Kg/m²):": {"min": 15.7, "max": 74.0, 'value': 40.8905, "step": 0.01},
    "Alcohol drinker status:": {"options": ["Never", "Previous", "Current"], "index": 2},
    "ApoA (0.3-2.75 g/L):": {"min": 0.3, "max": 2.75, 'value': 1.098, "step": 0.01},
    "HDL-C (0.25-4.50 mmol/L):": {"min": 0.25, "max": 4.5, 'value': 0.865, "step": 0.01},
    'Cholesterol (1.3-13.5 mmol/L):': {"min": 1.3, "max": 13.5, 'value': 6.012, "step": 0.01},
    'Arm fat mass (left) (0.05-16.0 Kg):': {"min": 0.05, "max": 16.0, 'value': 2.778, "step": 0.01},
    "Glycated haemoglobin (HbA1c) (13.5-325.0 mmol/mol):": {"min": 13.5, "max": 325.0, 'value': 43.9, "step": 0.01},
    'Hip circumference (27-200 cm):': {"min": 27.0, "max": 200.0, 'value': 116.0, "step": 0.01},
    "IRF (Immature reticulocyte fraction) (0-1 ratio):": {"min": 0.0, "max": 1.0, 'value': 0.379, "step": 0.01},
    "LSIDI (Long-standing illness, disability or infirmity):": {"options": ["Yes", "No"], "index": 0},
    'Trunk fat mass: (0.5-60.0 Kg)': {"min": 0.5, "max": 60.0, 'value': 48.0, "step": 0.01},
    'Usual walking pace': {"options": ["Slow pace", "Steady average pace", "Brisk pace"], "index": 1},
}


# =============================================================================
# 自定义CSS样式
# =============================================================================
def setup_custom_css():
    """设置自定义CSS样式"""
    st.markdown("""
    <style>
        /* 单选按钮组样式 */
        .stRadio > div {
            display: flex;
            justify-content: space-between;
            gap: 2rem;
        }

        .stRadio [role="radiogroup"] > div > label {
            flex: 1;
            padding: 2rem;
            border: 1px solid #ccc;
            border-radius: 20px;
            text-align: center;
            transition: all 0.3s;
        }

        .stRadio [role="radiogroup"] label span {
            font-size: 2.5rem !important;
            display: block;
            line-height: 1.2;
        }

        .stRadio [role="radiogroup"] label svg {
            width: 3rem !important;
            height: 3rem !important;
        }

        /* 侧边栏样式 */
        [data-testid="stSidebar"][aria-expanded="true"]{
            min-width: 450px;
            max-width: 450px;
        }

        [data-testid="stExpander"] {
            border: 0 !important;
            background-color: #B8D3FF;
        }

        [data-testid="stSidebar"] * {
            font-weight: bold !important;
        }

        /* 侧边栏标题样式 */
        [data-testid="stSidebar"] div[role="radio"] > div:first-child {
            font-size: 12px !important;
            color: #1a2b3c !important;
        }

        /* 数据表格样式 */
        .stDataFrame th, .stDataFrame td {
            font-weight: bold !important;
        }

        /* 标签页样式 */
        button[data-baseweb="tab"] > div[data-testid="stMarkdownContainer"] > p {
            font-size: 18px !important;
            font-weight: bold !important;
        }

        /* 居中标题样式 */
        .centered-title {
            text-align: center;
            font-size: 2.5em !important;
            font-weight: bold;
            margin: 0.5em 0;
        }
    </style>
    """, unsafe_allow_html=True)


# =============================================================================
# 会话状态初始化
# =============================================================================
def initialize_session_state():
    """初始化会话状态"""
    if 'state_initialized' not in st.session_state:
        st.session_state.update({
            'state_initialized': True,
            # 参数状态
            'params': {
                'changed': False,
                'current': None,
                'submitted': None  # 最近一次提交的参数
            },
            'run_clicked': False
        })


# =============================================================================
# 数据加载函数
# =============================================================================
@st.cache_resource
def load_resources():
    """加载模型和相关数据"""
    # 加载模型
    ref_model = CatBoostClassifier()
    ref_model.load_model(f'{FILEPATH}/data/catboost_model1.cbm')

    # 加载模型解释器
    explainer = joblib.load(f'{FILEPATH}/data/catboost_model1_shap_explainer.joblib')

    # 加载统计量
    ref_stats = np.load(f'{FILEPATH}/data/train_stats.npy', allow_pickle=True).item()

    # 加载指标
    ref_metrics = pd.read_parquet(f'{FILEPATH}/data/top10_model_metric.parquet')

    return ref_model, ref_stats, ref_metrics, explainer


# =============================================================================
# 数据处理函数
# =============================================================================
def normalize_data(features_data, ref_stats):
    """归一化特征数据"""
    normalized_data = {}
    for feat, feat_value in features_data.items():
        if feat not in ref_stats.keys():
            normalized_data[feat] = feat_value
            continue
        mean = ref_stats[feat]['mean']
        std = ref_stats[feat]['std']
        normalized_data[feat] = (feat_value - mean) / std
    return normalized_data


def transform_data(io_data, ordered_keys=FEATURES_ORDER):
    """转换输入数据格式"""
    # 键名替换
    new_data = {KEY_MAPPING[k]: v for k, v in io_data.items()}
    forceplot_data = {k: new_data[k] for k in ordered_keys if k in new_data}

    # 分类变量数值化
    for col, mapping in VALUE_MAPPING.items():
        if col in new_data:
            new_data[col] = mapping[new_data[col]]

    tran_order_data = {k: new_data[k] for k in ordered_keys if k in new_data}
    return tran_order_data, forceplot_data


def validate_inputs(input_dict):
    """检查输入字典中的缺失值"""
    missing_keys = []
    for key, value in input_dict.items():
        # 检查是否为None或空字符串
        if value is None or value == "--Select an option--":
            missing_keys.append(key)
    return missing_keys


# =============================================================================
# 界面组件函数
# =============================================================================
def io_feature_vals(feas_range, use_example=True):
    """生成特征输入界面"""
    current_params = {}
    for para_key, para_item in feas_range.items():
        if "options" in para_item.keys():
            options = para_item['options']
            if use_example:
                index = para_item["index"]
            else:
                options = ["--Select an option--"] + para_item['options']
                index = 0
            para_io = st.selectbox(
                label=para_key,
                options=options,
                index=index,
                key=f"selectbox_{para_key}",
            )
        else:
            value = para_item['value'] if use_example else None
            format = "%.0f" if para_item['step'] >= 1.0 else "%.3f"
            para_io = st.number_input(
                label=para_key,
                min_value=para_item['min'],
                max_value=para_item["max"],
                value=value,
                step=para_item['step'],
                format=format,
            )
        current_params[para_key] = para_io
    return current_params


def show_model_info_pred(show_index=0, run_clicked=False):
    """显示模型信息或预测结果的选择界面"""
    model_info = "📚 Model Introduction"
    model_pred = "🔍 Prediction Results"

    if run_clicked or st.session_state.params['changed']:
        show_index = 1

    view_mode = st.radio(
        "View Mode",
        options=[model_info, model_pred],
        index=show_index,
        horizontal=True,
        label_visibility="collapsed",
        key="main_view_mode_radio"
    )

    show_model_info = (view_mode == model_info)
    show_model_pred = (view_mode == model_pred)

    return show_model_info, show_model_pred


@st.cache_data
def model_basic_info():
    """显示模型基本信息"""
    st.subheader("Model Metrics")
    st.dataframe(
        ref_metrics,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Metrics": st.column_config.TextColumn(width="medium"),
            "Value": st.column_config.TextColumn(width="medium")
        }
    )

    # 加载图表
    roc_img = Image.open(f"{FILEPATH}/images/Model_0001_14features/ROC.png")
    shap_bar = Image.open(f"{FILEPATH}/images/Model_0001_14features/SHAP_Validation Set_BarPlot.png")
    shap_beeswarm = Image.open(f"{FILEPATH}/images/Model_0001_14features/SHAP_Validation Set_BeeswarmPlot.png")

    st.subheader("Model Figures")
    tab1, tab2, tab3 = st.tabs(["ROC Curve", "SHAP Barplot", "SHAP Beeswarm"])

    with tab1:
        col1, col2, col3 = st.columns([1, 3, 1])
        with col2:
            st.image(roc_img, caption=None, use_container_width=False)

    with tab2:
        col1, col2, col3 = st.columns([1, 3, 1])
        with col2:
            st.image(shap_bar, caption=None, use_container_width=False)

    with tab3:
        col1, col2, col3 = st.columns([1, 3, 1])
        with col2:
            st.image(shap_beeswarm, caption=None, use_container_width=False)


def get_risk_level(prob):
    """根据概率获取风险等级"""
    if prob < 0.257:
        return ("Low Risk", "#2ecc71")
    else:
        return ("High Risk", "#e74c3c")


@st.cache_resource
def pred_risk_score(io_paras, ref_stats):
    """预测风险分数并显示SHAP图"""
    pre_data, forceplot_data = transform_data(io_paras)
    norma_data = normalize_data(pre_data, ref_stats)
    arry_norma_data = np.array(list(norma_data.values())).reshape(1, -1)

    shap_values = explainer(np.array(arry_norma_data), check_additivity=False)
    # 对.values数组保留3位小数
    shap_values.values = np.round(shap_values.values, 3)[0]
    shap_values.base_values = np.round(shap_values.base_values, 3)
    shap_values.data = np.array(list(forceplot_data.values()))

    risk_prob = ref_model.predict_proba(arry_norma_data)[:, 1].item()

    # Feature Contribution waterfall plot
    st.subheader("Feature Contribution Waterfall Plot")
    st.write("")
    waterfall_data = copy.deepcopy(shap_values)
    waterfall_data.base_values = waterfall_data.base_values[0]
    # st.write(waterfall_data)
    col1, col2, col3 = st.columns([1, 3, 1])
    with col2:
        fig, ax = plt.subplots(figsize=(10, 6))
        shap.waterfall_plot(waterfall_data, show=False, max_display=14)
        plt.tight_layout()
        st.pyplot(fig)

    # force plot
    st.subheader("Feature Contribution Force Plot")
    st.write("")
    force_plot = shap.plots.force(shap_values,
                                  matplotlib=True,
                                  show=False,
                                  plot_cmap='DrDb',
                                  contribution_threshold=0.1,
                                  )
    st.pyplot(force_plot)

    return shap_values, risk_prob


def display_risk_probability(risk_prob):
    """显示风险概率可视化"""
    level, color = get_risk_level(risk_prob)
    st.markdown(f"""
        <style>
            .risk-bar {{
                height: 30px;
                background: linear-gradient(90deg, #FFE88E 0%, #FF9E7D 50%, #C86C6C 100%);
                border-radius: 15px;
                position: relative;
                margin: 20px 0 10px 0;  
            }}
            .risk-marker {{
                position: absolute;
                left: {risk_prob * 100}%;
                top: -5px;
                width: 2px;
                height: 40px;
                background: black;
            }}
            .risk-label {{
                position: absolute;
                left: {risk_prob * 100}%;
                top: -40px;
                transform: translateX(-70%);
                font-weight: bold;
                font-size: 20px;
                white-space: nowrap;
            }}
            .scale-container {{
                display: flex;
                justify-content: space-between;
                width: 100%;
                margin-top: 5px;
            }}
            .scale-tick {{
                position: relative;
                width: 1px;
                height: 10px;
                background: black;
            }}
            .scale-label {{
                position: absolute;
                top: 15px;
                left: 50%;
                transform: translateX(-50%);
                font-size: 18px;
            }}
        </style>

        <div class="risk-bar">
            <div class="risk-marker"></div>
            <div class="risk-label">Risk Probability: {risk_prob:.2%}</div>
        </div>

        <!-- 刻度标签容器 -->
        <div class="scale-container">
            <div style="position: relative;">
                <div class="scale-tick"></div>
                <div class="scale-label">0.0</div>
            </div>
            <div style="position: relative;">
                <div class="scale-tick" style="left: 50%;"></div>
                <div class="scale-label">0.5</div>
            </div>
            <div style="position: relative;">
                <div class="scale-tick" style="left: 100%;"></div>
                <div class="scale-label">1.0</div>
            </div>
        </div>
    """, unsafe_allow_html=True)


# =============================================================================
# 主应用程序
# =============================================================================
def main():
    # 初始化页面配置
    st.set_page_config(layout="wide")

    # 设置自定义CSS
    setup_custom_css()

    # 初始化会话状态
    initialize_session_state()

    # 加载资源
    global ref_model, ref_stats, ref_metrics, explainer
    ref_model, ref_stats, ref_metrics, explainer = load_resources()

    # 处理指标数据
    ref_metrics = ref_metrics.iloc[0, :].T
    ref_metrics = ref_metrics.reset_index()
    ref_metrics = ref_metrics.rename(columns={'index': 'Metrics', 0: 'Value'})

    # 页面标题
    st.markdown(
        """
        <h1 class="centered-title">Predicting Pancreatic Cancer Risk in New-Onset Diabetes: A UK Biobank-Based Model</h1>
        """,
        unsafe_allow_html=True
    )

    # 页面介绍
    context_io = 'This website presents a machine learning–based model developed and validated using UK Biobank data to predict the risk of pancreatic cancer among individuals with new-onset diabetes. By focusing on this high-risk subgroup, our approach aims to enable earlier identification and intervention in pancreatic cancer.'
    context_bold = f'<span style="font-weight:bold">{context_io}</span>'
    original_style = f'<p style="font-size: 18px;">{context_bold}</p>'
    st.markdown(original_style, unsafe_allow_html=True)
    st.divider()

    # 侧边栏 - 患者数据输入
    with st.sidebar.expander("Patient Data Entry", expanded=True):
        use_example = st.checkbox("Use example", value=True)
        io_paras = io_feature_vals(FEAS_RANGE, use_example)

        missing_fields = validate_inputs(io_paras)
        num_feas = len(io_paras.keys())
        miss_io_feas = len(missing_fields)
        miss_all = (miss_io_feas == num_feas)
        miss_part = (miss_io_feas < num_feas) and (miss_io_feas > 0)

        # 参数变化检测
        if st.session_state.params['submitted'] is not None:
            st.session_state.params['changed'] = (io_paras != st.session_state.params['submitted'])

        if st.session_state.params['changed']:
            st.warning("⚠️ Parameters updated. Click 'Predict Risk' to generate new results")
            st.session_state.run_clicked = False

        if st.button("Predict Risk",
                     type="primary" if st.session_state.run_clicked else "secondary",
                     use_container_width=True):
            st.session_state.params['changed'] = False
            st.session_state.run_clicked = True
            st.session_state.params['submitted'] = copy.deepcopy(io_paras)
            st.rerun()

    # 显示模型信息或预测结果
    show_model_info, show_model_pred = show_model_info_pred(
        show_index=0,
        run_clicked=st.session_state.run_clicked
    )

    # 根据状态显示不同内容
    if show_model_info:
        model_basic_info()
    elif miss_all and show_model_pred:
        st.info("👆 Input parameters in sidebar, then click [Predict Risk]")
    elif (miss_all or show_model_pred) and not st.session_state.run_clicked:
        st.info("👆 Input parameters in sidebar, then click [Predict Risk]")
    elif not st.session_state.run_clicked and show_model_pred:
        st.info("👆 Input parameters in sidebar, then click [Predict Risk]")
    elif miss_part and st.session_state.run_clicked:
        st.error(f"❌ Missing required input: {', '.join(missing_fields)}")
    elif (not missing_fields) and st.session_state.run_clicked and show_model_pred:
        st.subheader("Input Data")
        st.json(io_paras)

        # 预测风险
        _, risk_prob = pred_risk_score(io_paras, ref_stats)

        # 显示预测结果
        st.subheader("Predicted Result")
        st.write("")
        display_risk_probability(risk_prob)


# =============================================================================
# 运行应用程序
# =============================================================================
if __name__ == "__main__":
    main()