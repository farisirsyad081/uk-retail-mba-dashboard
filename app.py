import os
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

st.set_page_config(
    page_title="UK Retail Segmentation & Market Basket Analysis",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =========================================================
# UNIFIED PALETTE: SLATE NAVY (#1E3A8A) + TEAL (#0D9488) + AMBER (#D97706)
# =========================================================
PRIMARY_NAVY = "#1E3A8A"
PRIMARY_BLUE = "#2563EB"
ACCENT_TEAL = "#0D9488"
ACCENT_AMBER = "#D97706"
MUTED_SLATE = "#94A3B8"
CONTINUOUS_NAVY = ["#60A5FA", "#2563EB", "#1E40AF", "#0F172A"]

st.markdown(
    """
    <style>
    /* Soft canvas background so white cards stand out cleanly */
    .stApp {
        background-color: #F1F5F9;
        color: #1E293B;
    }

    /* Clean white sidebar with subtle border */
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E2E8F0;
    }

    /* Solid navy header block (flat, clean, no gradient) */
    .page-header {
        background-color: #1E3A8A;
        border-radius: 8px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1.15rem;
    }
    .page-header h1 {
        font-size: 1.65rem !important;
        font-weight: 700 !important;
        color: #FFFFFF !important;
        margin: 0 0 0.25rem 0 !important;
        letter-spacing: -0.01em;
    }
    .page-header p {
        font-size: 0.9rem;
        color: #CBD5E1;
        margin: 0;
    }
    .kpi-card {
        background-color: #FFFFFF;
        border: 1.5px solid #CBD5E1;
        border-radius: 8px;
        padding: 0.95rem 1.1rem;
        min-height: 92px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    .kpi-card .k-lbl {
        font-size: 0.8rem;
        font-weight: 600;
        color: #64748B;
        margin-bottom: 0.25rem;
    }
    .kpi-card .k-val {
        font-size: 1.45rem;
        font-weight: 700;
        color: #0F172A;
        line-height: 1.2;
    }

    /* White KPI cards with subtle elevation */
    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        padding: 0.95rem 1.1rem;
        border-radius: 10px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    div[data-testid="stMetricLabel"] {
        font-size: 0.8rem !important;
        font-weight: 600 !important;
        color: #64748B !important;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.45rem !important;
        font-weight: 700 !important;
        color: #0F172A !important;
    }

    /* White container cards with crisp border and seamless white interior */
    div[data-testid="stVerticalBlockBorderWrapper"],
    div[data-testid="stVerticalBlockBorderWrapper"] > div {
        background-color: #FFFFFF !important;
        border-radius: 8px !important;
    }
    div[data-testid="stVerticalBlockBorderWrapper"] {
        border: 1.5px solid #94A3B8 !important;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
    }

    /* Replace Streamlit default red accent on sliders, radios, checkboxes with Navy */
    :root {
        --primary-color: #1E3A8A;
    }
    input[type="checkbox"], input[type="radio"] {
        accent-color: #1E3A8A !important;
    }
    div[data-baseweb="slider"] div[role="slider"] {
        background-color: #1E3A8A !important;
        border-color: #1E3A8A !important;
    }
    div[data-baseweb="slider"] > div > div > div:nth-child(2) {
        background-color: #1E3A8A !important;
    }

    /* Override Streamlit default red tab highlight reliably */
    .stTabs [data-baseweb="tab-list"] {
        gap: 1.25rem;
        border-bottom: 1px solid #CBD5E1;
    }
    .stTabs [data-baseweb="tab"] {
        color: #64748B;
        font-weight: 600;
        padding-bottom: 0.6rem;
        border-bottom: 2px solid transparent;
    }
    .stTabs [data-baseweb="tab"][aria-selected="true"] {
        color: #1E3A8A !important;
        border-bottom: 2px solid #1E3A8A !important;
    }
    .stTabs [data-baseweb="tab-highlight"] {
        display: none !important;
    }

    /* Clean sidebar summary table rows */
    .sb-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 0.35rem 0;
        border-bottom: 1px dashed #E2E8F0;
        font-size: 0.86rem;
    }
    .sb-row span.lbl {
        color: #475569;
    }
    .sb-row span.val {
        font-weight: 600;
        color: #0F172A;
    }

    /* Soft color-blocked callout box */
    .note-box {
        background-color: #EFF6FF;
        border: 1px solid #BFDBFE;
        padding: 0.9rem 1.15rem;
        border-radius: 8px;
        margin-bottom: 1rem;
    }
    .note-box strong {
        color: #0F172A;
    }
    .note-box p {
        margin: 0.25rem 0 0 0;
        color: #475569;
        font-size: 0.9rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
NON_PRODUCTS = ["DOTCOM POSTAGE", "POSTAGE", "MANUAL"]

CLUSTER_LABELS = {
    0: "Cluster 0: Medium Baskets",
    1: "Cluster 1: Large / Wholesale Baskets",
    2: "Cluster 2: Small Retail Baskets",
}

CLUSTER_COLORS = {
    "Cluster 0: Medium Baskets": PRIMARY_BLUE,
    "Cluster 1: Large / Wholesale Baskets": ACCENT_AMBER,
    "Cluster 2: Small Retail Baskets": ACCENT_TEAL,
}

CLUSTER_NOTES = {
    0: (
        "Cluster 0: Medium Baskets (57.63% of modeled invoices)",
        "Average 18.37 unique products and £296.77 per invoice. Represents standard retail orders suitable for themed product bundles.",
        PRIMARY_BLUE,
    ),
    1: (
        "Cluster 1: Large / Wholesale Baskets (25.55% of modeled invoices)",
        "Average 66.57 unique products and £1,217.03 per invoice. High-volume B2B or reseller orders generating 793,364 rules at min_support = 0.01.",
        ACCENT_AMBER,
    ),
    2: (
        "Cluster 2: Small Retail Baskets (16.82% of modeled invoices)",
        "Average 5.95 unique products and £90.97 per invoice. Small everyday orders with sparse co-occurrence (6 rules at min_support = 0.01).",
        ACCENT_TEAL,
    ),
}

RULE_COLS = [
    "Scope",
    "min_support_setting",
    "antecedents",
    "consequents",
    "support",
    "confidence",
    "lift",
]

RULE_DTYPES = {
    "Scope": "category",
    "min_support_setting": "float32",
    "antecedents": "string",
    "consequents": "string",
    "support": "float32",
    "confidence": "float32",
    "lift": "float32",
}


@st.cache_data
def load_csv(filename: str) -> pd.DataFrame:
    path = os.path.join(DATA_DIR, filename)
    if os.path.exists(path):
        return pd.read_csv(path)
    return pd.DataFrame()


@st.cache_data
def load_rules() -> pd.DataFrame:
    gz_path = os.path.join(DATA_DIR, "rules_mba.csv.gz")
    csv_path = os.path.join(DATA_DIR, "rules_mba.csv")
    target = gz_path if os.path.exists(gz_path) else csv_path
    if os.path.exists(target):
        return pd.read_csv(target, usecols=RULE_COLS, dtype=RULE_DTYPES)
    return pd.DataFrame()


monthly_df = load_csv("monthly_summary.csv")
product_df = load_csv("product_summary.csv")
basket_df = load_csv("basket_size.csv")
eval_df = load_csv("kmeans_eval.csv")
cluster_summary_df = load_csv("cluster_summary.csv")
invoice_clusters_df = load_csv("invoice_clusters.csv")
apriori_eval_df = load_csv("apriori_evaluation.csv")
rules_df = load_rules()

# =========================================================
# HEADER
# =========================================================
st.markdown(
    """
    <div class="page-header">
        <h1>UK Online Retail Segmentation &amp; Market Basket Analysis</h1>
        <p>Department of Statistics, ITS &nbsp;|&nbsp; Dec 2010 – Dec 2011 &nbsp;|&nbsp; K-Means Clustering (K = 3) &amp; Apriori Association Rules</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# =========================================================
# SIDEBAR
# =========================================================
with st.sidebar:
    st.subheader("Controls")
    exclude_non_prod = st.checkbox(
        "Exclude non-product items (DOTCOM POSTAGE, POSTAGE, MANUAL)",
        value=True,
    )
    st.divider()
    st.subheader("Dataset Summary")
    st.markdown(
        f"""
        <div class="sb-row"><span class="lbl">Raw records</span><span class="val">522,064</span></div>
        <div class="sb-row"><span class="lbl">After cleaning</span><span class="val">514,848</span></div>
        <div class="sb-row"><span class="lbl">UK subset</span><span class="val">480,472</span></div>
        <div class="sb-row"><span class="lbl">Valid product rows</span><span class="val">479,268</span></div>
        <div class="sb-row"><span class="lbl">Modeled invoices</span><span class="val">16,524</span></div>
        <div class="sb-row"><span class="lbl">Unique products</span><span class="val">3,993</span></div>
        <div class="sb-row" style="border-bottom:none;"><span class="lbl">Apriori rules</span><span class="val">{len(rules_df):,}</span></div>
        """,
        unsafe_allow_html=True,
    )
    st.divider()
    st.caption("Prepared by Faris Irsyad & Muhammad Lutfi")

# =========================================================
# TABS
# =========================================================
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "Overview & EDA",
        "K-Means Clustering",
        "Association Rules",
        "Product Bundling",
    ]
)

# =========================================================
# TAB 1: OVERVIEW & EDA
# =========================================================
with tab1:
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.markdown('<div class="kpi-card"><div class="k-lbl">Clean UK Rows</div><div class="k-val">480,472</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="kpi-card"><div class="k-lbl">Valid Invoices</div><div class="k-val">17,933</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="kpi-card"><div class="k-lbl">Modeled Invoices</div><div class="k-val">16,524</div></div>', unsafe_allow_html=True)
    with c4:
        st.markdown('<div class="kpi-card"><div class="k-lbl">Unique Products</div><div class="k-val">3,993</div></div>', unsafe_allow_html=True)
    with c5:
        st.markdown('<div class="kpi-card"><div class="k-lbl">Valid Product Sales</div><div class="k-val">£8.77M</div></div>', unsafe_allow_html=True)

    st.write("")
    col_trend, col_funnel = st.columns([2, 1])

    with col_trend:
        with st.container(border=True):
            st.subheader("Monthly Transactions & Revenue")
            if not monthly_df.empty:
                months_list = list(monthly_df["Month"])
                start_m, end_m = st.select_slider(
                    "Month range:",
                    options=months_list,
                    value=(months_list[0], months_list[-1]),
                )
                i1, i2 = months_list.index(start_m), months_list.index(end_m)
                m_view = monthly_df.iloc[i1 : i2 + 1]

                fig_month = make_subplots(specs=[[{"secondary_y": True}]])
                fig_month.add_trace(
                    go.Bar(
                        x=m_view["Month"],
                        y=m_view["Total_Transactions"],
                        name="Invoices",
                        marker_color=PRIMARY_BLUE,
                        opacity=0.88,
                    ),
                    secondary_y=False,
                )
                fig_month.add_trace(
                    go.Scatter(
                        x=m_view["Month"],
                        y=m_view["Total_Sales"],
                        name="Sales (£)",
                        mode="lines+markers",
                        line=dict(color=ACCENT_AMBER, width=2.5),
                        marker=dict(size=6),
                    ),
                    secondary_y=True,
                )
                fig_month.update_layout(
                    template="plotly_white",
                    height=350,
                    hovermode="x unified",
                    margin=dict(l=10, r=10, t=20, b=10),
                    legend=dict(orientation="h", y=1.12),
                )
                fig_month.update_yaxes(title_text="Invoices", secondary_y=False)
                fig_month.update_yaxes(title_text="Sales (£)", secondary_y=True)
                st.plotly_chart(fig_month, use_container_width=True)

    with col_funnel:
        with st.container(border=True):
            st.subheader("Data Filtering Stages")
            funnel_stages = [
                "Raw Dataset",
                "Cleaned Rows",
                "UK Only",
                "Valid Products",
            ]
            funnel_vals = [522064, 514848, 480472, 479268]
            fig_funnel = go.Figure(
                go.Funnel(
                    y=funnel_stages,
                    x=funnel_vals,
                    textinfo="value+percent initial",
                    marker={"color": [PRIMARY_NAVY, PRIMARY_BLUE, "#3B82F6", ACCENT_TEAL]},
                )
            )
            fig_funnel.update_layout(
                template="plotly_white",
                height=415,
                margin=dict(l=10, r=10, t=10, b=10),
            )
            st.plotly_chart(fig_funnel, use_container_width=True)

    col_left, col_right = st.columns(2)

    with col_left:
        with st.container(border=True):
            st.subheader("Top Products")
            p_c1, p_c2 = st.columns([2, 1])
            metric_choice = p_c1.radio(
                "Metric:",
                ["Invoice_Count", "Total_Quantity", "Total_Sales"],
                horizontal=True,
            )
            top_n = p_c2.slider("Show top:", 5, 25, 10)
            prod_search = st.text_input("Filter by product name:", placeholder="e.g., JUMBO BAG, REGENCY")

            if not product_df.empty:
                p_view = product_df.copy()
                if exclude_non_prod:
                    p_view = p_view[~p_view["Itemname"].isin(NON_PRODUCTS)]
                if prod_search.strip():
                    p_view = p_view[
                        p_view["Itemname"].str.contains(prod_search.strip(), case=False, na=False)
                    ]
                top_df = p_view.sort_values(metric_choice, ascending=False).head(top_n)
                fig_top = px.bar(
                    top_df.sort_values(metric_choice, ascending=True),
                    x=metric_choice,
                    y="Itemname",
                    orientation="h",
                    color=metric_choice,
                    color_continuous_scale=CONTINUOUS_NAVY,
                )
                fig_top.update_layout(
                    template="plotly_white",
                    height=390,
                    showlegend=False,
                    coloraxis_showscale=False,
                    margin=dict(l=10, r=10, t=10, b=10),
                    yaxis_title="",
                )
                st.plotly_chart(fig_top, use_container_width=True)

    with col_right:
        with st.container(border=True):
            st.subheader("Basket Size Distribution")
            if not basket_df.empty:
                bins = [0, 1, 2, 5, 10, 20, 50, 10000]
                labels = [
                    "1 Item (Excluded)",
                    "2 Items",
                    "3-5 Items",
                    "6-10 Items",
                    "11-20 Items",
                    "21-50 Items",
                    ">50 Items",
                ]
                b_copy = basket_df.copy()
                b_copy["Group"] = pd.cut(
                    b_copy["Unique_Products_Per_Invoice"], bins=bins, labels=labels
                )
                b_grouped = (
                    b_copy.groupby("Group", observed=False)["Number_of_Invoices"]
                    .sum()
                    .reset_index()
                )
                b_grouped["Color"] = [
                    MUTED_SLATE if "Excluded" in str(g) else PRIMARY_BLUE
                    for g in b_grouped["Group"]
                ]
                fig_basket = go.Figure(
                    go.Bar(
                        x=b_grouped["Group"],
                        y=b_grouped["Number_of_Invoices"],
                        text=b_grouped["Number_of_Invoices"],
                        textposition="outside",
                        marker_color=b_grouped["Color"],
                    )
                )
                fig_basket.update_layout(
                    template="plotly_white",
                    height=465,
                    margin=dict(l=10, r=10, t=25, b=10),
                    xaxis_title="Unique Products per Invoice",
                    yaxis_title="Number of Invoices",
                )
                st.plotly_chart(fig_basket, use_container_width=True)

# =========================================================
# TAB 2: K-MEANS CLUSTERING
# =========================================================
with tab2:
    with st.container(border=True):
        st.subheader("Cluster Evaluation: SSE & Silhouette Score (K = 2 to 6)")
        if not eval_df.empty:
            fig_eval = make_subplots(specs=[[{"secondary_y": True}]])
            fig_eval.add_trace(
                go.Scatter(
                    x=eval_df["K"],
                    y=eval_df["SSE"],
                    name="SSE (Inertia)",
                    mode="lines+markers",
                    line=dict(color=PRIMARY_BLUE, width=2.5),
                    marker=dict(size=7),
                ),
                secondary_y=False,
            )
            fig_eval.add_trace(
                go.Scatter(
                    x=eval_df["K"],
                    y=eval_df["Silhouette_Score"],
                    name="Silhouette Score",
                    mode="lines+markers",
                    line=dict(color=ACCENT_AMBER, width=2.5, dash="dot"),
                    marker=dict(size=7),
                ),
                secondary_y=True,
            )
            fig_eval.add_vline(
                x=3,
                line_dash="dash",
                line_color=ACCENT_TEAL,
                annotation_text="K = 3",
                annotation_position="top right",
            )
            fig_eval.update_layout(
                template="plotly_white",
                height=330,
                hovermode="x unified",
                margin=dict(l=10, r=10, t=25, b=10),
                legend=dict(orientation="h", y=1.12),
            )
            fig_eval.update_xaxes(title_text="Number of Clusters (K)", dtick=1)
            fig_eval.update_yaxes(title_text="SSE", secondary_y=False)
            fig_eval.update_yaxes(title_text="Silhouette Score", secondary_y=True)
            st.plotly_chart(fig_eval, use_container_width=True)

    st.subheader("Cluster Summary (K = 3)")
    sel_cluster = st.radio(
        "Filter segment:",
        ["All Clusters", 0, 1, 2],
        format_func=lambda x: "All Clusters" if x == "All Clusters" else CLUSTER_LABELS[x],
        horizontal=True,
    )

    CLUSTER_BG = {0: ("#EFF6FF", "#BFDBFE"), 1: ("#FFFBEB", "#FDE68A"), 2: ("#ECFDF5", "#A7F3D0")}
    if sel_cluster != "All Clusters":
        title, desc, _ = CLUSTER_NOTES[sel_cluster]
        bg, bd = CLUSTER_BG[sel_cluster]
        st.markdown(
            f"""
            <div class="note-box" style="background-color: {bg}; border-color: {bd};">
                <strong>{title}</strong>
                <p>{desc}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if not cluster_summary_df.empty:
        cs = cluster_summary_df.copy()
        cs["Segment"] = cs["Cluster"].map(CLUSTER_LABELS)
        cols = ["Cluster", "Segment"] + [
            c for c in cs.columns if c not in ("Cluster", "Segment")
        ]
        st.dataframe(cs[cols], use_container_width=True, hide_index=True)

    with st.container(border=True):
        st.subheader("Invoice Distribution by Cluster")
        if not invoice_clusters_df.empty:
            ic = invoice_clusters_df.copy()
            if sel_cluster != "All Clusters":
                ic = ic[ic["Cluster"] == sel_cluster]
            ic["Segment"] = ic["Cluster"].map(CLUSTER_LABELS)
            sample_n = min(4000, len(ic))
            ic_sample = ic.sample(sample_n, random_state=42)

            s_col1, s_col2 = st.columns(2)
            view_dim = s_col1.radio("View:", ["2D Scatter", "3D Scatter"], horizontal=True)
            axis_mode = s_col2.radio(
                "Scale:",
                ["Log Scale (Model Space)", "Original Scale (< 99th pct)"],
                horizontal=True,
            )

            if view_dim == "3D Scatter":
                fig_sc = px.scatter_3d(
                    ic_sample,
                    x="Log_Total_Quantity" if "Log" in axis_mode else "Total_Quantity",
                    y="Log_Total_Transaction" if "Log" in axis_mode else "Total_Transaction",
                    z="Unique_Products",
                    color="Segment",
                    color_discrete_map=CLUSTER_COLORS,
                    hover_data=["BillNo", "Total_Quantity", "Total_Transaction"],
                    opacity=0.7,
                )
                fig_sc.update_layout(height=500, margin=dict(l=0, r=0, t=10, b=0))
            else:
                if "Log" in axis_mode:
                    fig_sc = px.scatter(
                        ic_sample,
                        x="Log_Total_Quantity",
                        y="Log_Total_Transaction",
                        color="Segment",
                        color_discrete_map=CLUSTER_COLORS,
                        hover_data=["BillNo", "Unique_Products", "Total_Quantity", "Total_Transaction"],
                        opacity=0.7,
                    )
                else:
                    q99_q = ic_sample["Total_Quantity"].quantile(0.99)
                    q99_t = ic_sample["Total_Transaction"].quantile(0.99)
                    ic_trim = ic_sample[
                        (ic_sample["Total_Quantity"] <= q99_q)
                        & (ic_sample["Total_Transaction"] <= q99_t)
                    ]
                    fig_sc = px.scatter(
                        ic_trim,
                        x="Total_Quantity",
                        y="Total_Transaction",
                        color="Segment",
                        color_discrete_map=CLUSTER_COLORS,
                        hover_data=["BillNo", "Unique_Products"],
                        opacity=0.7,
                    )
                fig_sc.update_layout(
                    template="plotly_white",
                    height=430,
                    margin=dict(l=10, r=10, t=10, b=10),
                )
            st.plotly_chart(fig_sc, use_container_width=True)

# =========================================================
# TAB 3: ASSOCIATION RULES
# =========================================================
with tab3:
    if not apriori_eval_df.empty:
        with st.container(border=True):
            st.subheader("Apriori Evaluation by Scope and Minimum Support")
            e1, e2 = st.columns([1.25, 1])
            with e1:
                display_cols = [
                    "Scope",
                    "Transactions",
                    "Candidate_Products",
                    "Min_Support",
                    "Frequent_Itemsets",
                    "Rules_After_Lift",
                    "Runtime_Seconds",
                ]
                avail_cols = [c for c in display_cols if c in apriori_eval_df.columns]
                st.dataframe(apriori_eval_df[avail_cols], use_container_width=True, hide_index=True)
            with e2:
                fig_eval_bar = px.bar(
                    apriori_eval_df,
                    x="Scope",
                    y="Rules_After_Lift",
                    color=apriori_eval_df["Min_Support"].astype(str),
                    barmode="group",
                    log_y=True,
                    text="Rules_After_Lift",
                    labels={"color": "Min Support", "Rules_After_Lift": "Rules (Log Scale)"},
                    color_discrete_sequence=[PRIMARY_NAVY, PRIMARY_BLUE, ACCENT_TEAL],
                )
                fig_eval_bar.update_layout(
                    template="plotly_white",
                    height=330,
                    margin=dict(l=10, r=10, t=10, b=10),
                )
                st.plotly_chart(fig_eval_bar, use_container_width=True)

    if not rules_df.empty:
        with st.container(border=True):
            st.subheader("Rules Filter")
            f1, f2, f3, f4, f5 = st.columns([1.1, 1, 1.2, 1.2, 1.5])

            scopes = ["All_UK", "Cluster_0", "Cluster_1", "Cluster_2"]
            avail_scopes = [s for s in scopes if s in rules_df["Scope"].unique()]
            selected_scope = f1.selectbox("Scope", avail_scopes)

            sup_vals = sorted(
                [round(float(x), 2) for x in rules_df["min_support_setting"].dropna().unique()]
            )
            selected_sup = f2.selectbox("Min Support", sup_vals)
            min_conf = f3.slider("Min Confidence", 0.30, 1.00, 0.30, 0.05)
            min_lift = f4.slider("Min Lift", 1.0, 20.0, 1.0, 0.5)
            keyword = f5.text_input("Search keyword:", placeholder="e.g., JUMBO, TEA, HERB")

            filtered = rules_df[
                (rules_df["Scope"] == selected_scope)
                & (np.isclose(rules_df["min_support_setting"], selected_sup, atol=1e-4))
                & (rules_df["confidence"] >= min_conf)
                & (rules_df["lift"] >= min_lift)
            ]

            if keyword.strip():
                kw = keyword.strip()
                filtered = filtered[
                    filtered["antecedents"].str.contains(kw, case=False, na=False)
                    | filtered["consequents"].str.contains(kw, case=False, na=False)
                ]

            filtered = filtered.sort_values("lift", ascending=False)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Rules Matched", f"{len(filtered):,}")
            m2.metric("Mean Confidence", f"{filtered['confidence'].mean():.3f}" if len(filtered) else "0")
            m3.metric("Mean Lift", f"{filtered['lift'].mean():.2f}" if len(filtered) else "0")
            m4.metric("Max Lift", f"{filtered['lift'].max():.2f}" if len(filtered) else "0")

            if len(filtered) > 0:
                plot_df = filtered.head(3000) if len(filtered) > 3000 else filtered
                if len(filtered) > 3000:
                    st.caption(
                        f"Displaying top 3,000 rules by Lift out of {len(filtered):,} matched rules."
                    )

                c_sc, c_bar = st.columns([1.15, 1])
                with c_sc:
                    fig_rules = px.scatter(
                        plot_df,
                        x="support",
                        y="confidence",
                        size="lift",
                        color="lift",
                        size_max=18,
                        hover_data=["antecedents", "consequents", "lift"],
                        color_continuous_scale=[ACCENT_TEAL, PRIMARY_BLUE, PRIMARY_NAVY],
                        title="Support vs Confidence (Color & Size = Lift)",
                    )
                    fig_rules.update_traces(
                        marker=dict(
                            opacity=0.78,
                            line=dict(width=0.4, color="rgba(15, 23, 42, 0.35)"),
                        )
                    )
                    fig_rules.update_layout(
                        template="plotly_white",
                        height=400,
                        margin=dict(l=10, r=10, t=40, b=10),
                    )
                    st.plotly_chart(fig_rules, use_container_width=True)

                with c_bar:
                    top_rules = filtered.head(10).copy()
                    top_rules["Rule"] = (
                        top_rules["antecedents"].str.slice(0, 20)
                        + " -> "
                        + top_rules["consequents"].str.slice(0, 20)
                    )
                    fig_top_r = px.bar(
                        top_rules.sort_values("lift", ascending=True),
                        x="lift",
                        y="Rule",
                        orientation="h",
                        color="confidence",
                        color_continuous_scale=CONTINUOUS_NAVY,
                        title="Top 10 Rules by Lift",
                    )
                    fig_top_r.update_layout(
                        template="plotly_white",
                        height=400,
                        yaxis_title="",
                        margin=dict(l=10, r=10, t=40, b=10),
                    )
                    st.plotly_chart(fig_top_r, use_container_width=True)

                st.dataframe(
                    filtered[["antecedents", "consequents", "support", "confidence", "lift"]].head(100),
                    use_container_width=True,
                    hide_index=True,
                )

                csv_bytes = filtered.head(5000).to_csv(index=False).encode("utf-8")
                st.download_button(
                    "Download Filtered Rules (Top 5,000 CSV)",
                    data=csv_bytes,
                    file_name=f"apriori_rules_{selected_scope}_sup{selected_sup}.csv",
                    mime="text/csv",
                )
            else:
                st.info("No rules match the current filters.")

# =========================================================
# TAB 4: PRODUCT BUNDLING
# =========================================================
with tab4:
    if not rules_df.empty:
        st.subheader("Product Bundling Lookup")
        st.caption(
            "Select a segment, minimum support, and one or more products to inspect frequently co-purchased items."
        )

        b1, b2 = st.columns(2)
        scope_opts = [
            s for s in ["All_UK", "Cluster_0", "Cluster_1", "Cluster_2"]
            if s in rules_df["Scope"].unique()
        ]
        b_scope = b1.selectbox("Segment", scope_opts, key="bundle_scope")

        sup_opts = sorted(
            [round(float(x), 2) for x in rules_df["min_support_setting"].dropna().unique()]
        )
        b_sup = b2.selectbox("Min Support Setting", sup_opts, key="bundle_sup")

        sub_r = rules_df[
            (rules_df["Scope"] == b_scope)
            & (np.isclose(rules_df["min_support_setting"], b_sup, atol=1e-4))
        ]

        if not sub_r.empty:
            single_items = sorted(
                {
                    item.strip()
                    for row in sub_r["antecedents"].dropna().unique()
                    for item in str(row).split(",")
                }
            )
            cart_items = st.multiselect(
                "Selected items in basket (up to 4):",
                options=single_items,
                default=[single_items[0]] if single_items else [],
                max_selections=4,
            )

            if cart_items:
                mask = pd.Series(False, index=sub_r.index)
                for item in cart_items:
                    mask = mask | sub_r["antecedents"].str.contains(item, regex=False, na=False)

                matches = (
                    sub_r[mask]
                    .sort_values(["lift", "confidence"], ascending=False)
                    .drop_duplicates(subset=["consequents"])
                )
                matches = matches[
                    ~matches["consequents"].apply(
                        lambda c: any(ci == str(c).strip() for ci in cart_items)
                    )
                ]

                if not matches.empty:
                    top3 = matches.head(3)
                    rc_cols = st.columns(len(top3))
                    for idx, (_, row) in enumerate(top3.iterrows()):
                        with rc_cols[idx]:
                            st.metric(
                                label=f"Rank #{idx + 1}",
                                value=f"Lift {row['lift']:.2f}",
                                delta=f"Confidence {row['confidence'] * 100:.1f}%",
                            )
                            st.markdown(f"**{row['consequents']}**")
                            st.caption(f"Antecedent: `{row['antecedents']}`")

                    fig_rec = px.bar(
                        matches.head(12).sort_values("lift", ascending=True),
                        x="lift",
                        y="consequents",
                        orientation="h",
                        color="confidence",
                        color_continuous_scale=CONTINUOUS_NAVY,
                        title="Top Co-Purchased Products by Lift",
                    )
                    fig_rec.update_layout(
                        template="plotly_white",
                        height=380,
                        yaxis_title="",
                    )
                    st.plotly_chart(fig_rec, use_container_width=True)

                    st.dataframe(
                        matches[["antecedents", "consequents", "support", "confidence", "lift"]].head(20),
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    st.info("No matching co-purchased items found for this selection.")
            else:
                st.info("Select at least one item to view bundling rules.")
        else:
            st.info(
                "No rules available for this segment and minimum support setting (Cluster 2 has 0 rules at min_support >= 0.02)."
            )