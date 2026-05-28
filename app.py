import streamlit as st
import numpy as np
import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.data import generate_anomaly_data
from src.model import AnomalyDetector

st.set_page_config(page_title="Anomaly Detector", page_icon="🔍", layout="wide")
st.title("🔍 Anomaly Detector")
st.markdown("Detect outliers using Isolation Forest, LOF, or One-Class SVM.")

X, y, fn = generate_anomaly_data()

tab1, tab2 = st.tabs(["Detect", "Compare Methods"])

with tab1:
    c1, c2 = st.columns(2)
    with c1:
        method = st.selectbox("Method", ["isolation_forest", "lof", "one_class_svm"])
    with c2:
        contamination = st.slider("Contamination", 0.01, 0.3, 0.1, 0.01)

    if st.button("Run Detection", type="primary"):
        with st.spinner("Detecting anomalies..."):
            detector = AnomalyDetector(method=method, contamination=contamination)
            detector.fit(X, fn)
            results = detector.evaluate(X, y)
            scores = detector.anomaly_scores(X)
        c1, c2, c3 = st.columns(3)
        c1.metric("Precision", f"{results['precision']:.2%}")
        c2.metric("Recall", f"{results['recall']:.2%}")
        c3.metric("F1 Score", f"{results['f1']:.2%}")
        st.metric("Anomalies Detected", f"{results['n_anomalies_detected']} / {len(X)}")
        chart_df = pd.DataFrame({"Score": scores, "Label": y.astype(str)})
        st.scatter_chart(chart_df, x=None, y="Score", color="Label", size=20)

with tab2:
    st.subheader("Method Comparison")
    if st.button("Compare All Methods", type="primary"):
        results = []
        for m in ["isolation_forest", "lof", "one_class_svm"]:
            d = AnomalyDetector(method=m, contamination=0.1)
            d.fit(X, fn)
            r = d.evaluate(X, y)
            results.append({"Method": m, "Precision": r["precision"], "Recall": r["recall"], "F1": r["f1"]})
        df = pd.DataFrame(results)
        st.dataframe(df.set_index("Method"), use_container_width=True)
        st.bar_chart(df.set_index("Method")[["Precision", "Recall", "F1"]])
