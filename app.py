# -*- coding: utf-8 -*-
"""
红酒质量在线预测平台
作者：曾静仪  学号：20255102090141
"""
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="红酒质量预测平台", layout="wide")

# ---------- 加载已训练好的模型（真实调用 model.pkl） ----------
@st.cache_resource
def load_bundle():
    return joblib.load("model.pkl")

try:
    bundle = load_bundle()
    model = bundle["model"]
    features = bundle["features"]
    defaults = bundle["defaults"]
except Exception as e:
    st.error("模型加载失败，请确认 model.pkl 与本文件在同一目录。错误信息：%s" % e)
    st.stop()

# ---------- 页面 ----------
st.title("🍷 红酒质量在线预测平台")
st.caption("依据理化检测指标判断该红酒是否为优质酒（quality ≥ 6）。模型：逻辑回归")

st.subheader("一、输入理化指标")
st.write("各项数值默认取训练数据的中位数，可自行修改后点击下方按钮预测。")

values = {}
cols = st.columns(3)
for i, f in enumerate(features):
    with cols[i % 3]:
        values[f] = st.number_input(
            label=f,
            value=float(defaults[f]),
            step=0.1,
            format="%.4f",
            key="in_%d" % i,
        )

st.subheader("二、预测结果")

# ---------- 输入校验 ----------
def check(vals):
    problems = []
    for k, v in vals.items():
        if v is None:
            problems.append("「%s」不能为空" % k)
        elif v < 0:
            problems.append("「%s」不能为负数" % k)
    if not (-5 <= vals.get("pH", 3) <= 14):
        problems.append("pH 应在 0~14 之间，请检查输入")
    if vals.get("alcohol", 10) > 25:
        problems.append("酒精浓度异常偏高（>25），请检查输入")
    return problems

if st.button("开始预测", type="primary"):
    problems = check(values)
    if problems:
        st.warning("输入有误：\n\n- " + "\n- ".join(problems))
    else:
        X_new = pd.DataFrame([[values[f] for f in features]], columns=features)
        try:
            pred = int(model.predict(X_new)[0])
            proba = float(model.predict_proba(X_new)[0][1])
        except Exception as e:
            st.error("预测过程出错：%s" % e)
            st.stop()

        c1, c2 = st.columns(2)
        with c1:
            if pred == 1:
                st.success("预测结果：优质酒（quality ≥ 6）")
            else:
                st.warning("预测结果：普通酒（quality < 6）")
        with c2:
            st.metric("判定为优质酒的概率", "%.2f%%" % (proba * 100))

        st.progress(min(max(proba, 0.0), 1.0))

with st.expander("查看本次输入的完整数据"):
    st.dataframe(pd.DataFrame([values]), use_container_width=True)

st.divider()
st.caption("说明：平台输出为模型预测值，仅供初筛参考，不能完全替代专业品鉴。")
#（注：内容由AI生成）
