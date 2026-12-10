import os
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

st.set_page_config(
    page_title="UK Retail Segmentation & Market Basket Analysis",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =========================================================
# CUSTOM MODERN STYLING (CSS)
# =========================================================
st.markdown(
    """
    <style>
    /* Global background & typography */
    .stApp {
        background-color: #F6F8FC;
    }
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0F172A 0%, #1E293B 100%);
        color: #E2E8F0;
    }
    section[data-testid="stSidebar"] * {
        color: #E2E8F0 !important;
    }
    section[data-testid="stSidebar"] .stMarkdown code {
        background-color: rgba(255, 255, 255, 0.12) !important;
        color: #38BDF8 !important;
        padding: 2px 6px;
        border-radius: 4px;
    }

    /* Hero Banner */
    .hero-banner {
        background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 55%, #0EA5E9 100%);
        padding: 1.75rem 2rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 1.25rem;
        box-shadow: 0 10px 25px rgba(15, 23, 42, 0.12);
    }
    .hero-banner h1 {
        color: #FFFFFF !important;
        font-size: 1.85rem !important;
        font-weight: 700 !important;
        margin: 0 0 0.4rem 0 !important;
        letter-spacing: -0.02em;
    }
    .hero-banner p {
        color: #E0F2FE !important;
        font-size: 0.96rem;
        margin: 0 0 0.9rem 0;
    }
    .badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
    }
    .hero-badge {
        background: rgba(255, 255, 255, 0.15);
        border: 1px solid rgba(255, 255, 255, 0.28);
        color: #FFFFFF;
        padding: 0.28rem 0.75rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 500;
    }

    /* Metric Cards */
    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-top: 4px solid #2563EB;
        padding: 1rem 1.15rem;
        border-radius: 12px;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }
    div[data-testid="stMetricLabel"] {
        font-size: 0.82rem !important;
        font-weight: 600 !important;
        color: #64748B !important;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.55rem !important;
        font-weight: 700 !important;
        color: #0F172A !important;
    }

    /* Modern Pill Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: #E2E8F0;
        padding: 6px;
        border-radius: 12px;
        margin-bottom: 1rem;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 8px 16px;
        font-weight: 600;
        color: #334155;
        background-color: transparent;
        border: none;
    }
    .stTabs [aria-selected="true"] {
        background-color: #FFFFFF !important;
        color: #1D4ED8 !important;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.08);
    }

    /* Info / Strategy Cards */
    .strategy-card {
        background: #FFFFFF;
        border-left: 5px solid #2563EB;
        border-radius: 10px;
        padding: 1rem 1.25rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        margin-bottom: 1rem;
    }
    .strategy-card h4 {
        margin: 0 0 0.35rem 0;
        color: #0F172A;
    }
    .strategy-card p {
        margin: 0;
        color: #475569;
        font-size: 0.92rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
NON_PRODUCTS = ["DOTCOM POSTAGE", "POSTAGE", "MANUAL"]

CLUSTER_LABELS = {
    0: "Cluster 0 — Medium Baskets",
    1: "Cluster 1 — Large / Wholesale Baskets",
    2: "Cluster 2 — Small Retail Baskets",
}

CLUSTER_COLORS = {
    "Cluster 0 — Medium Baskets": "#2563EB",
    "Cluster 1 — Large / Wholesale Baskets": "#F97316",
    "Cluster 2 — Small Retail Baskets": "#10B981",
}

CLUSTER_INSIGHTS = {
    0: (
        "Medium Baskets (57.63% of invoices)",
        "Core everyday retail segment averaging 18.37 unique items and £296.77 per invoice. Ideal for themed cross-sell bundles and seasonal promotions.",
        "#2563EB",
    ),
    1: (
        "Large / Wholesale Baskets (25.55% of invoices)",
        "High-volume B2B / reseller buyers averaging 66.57 unique items and £1,217.03 per invoice. Generates 793,364 rules at min_support=0.01; best suited for bulk multi-pack discounts and tiered pricing.",
        "#F97316",
    ),
    2: (
        "Small Retail Baskets (16.82% of invoices)",
        "Low-volume casual shoppers averaging 5.95 unique items and £90.97 per invoice. Best targeted with impulse add-on pairs and free-shipping threshold nudges.",
        "#10B981",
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
# HERO BANNER
# =========================================================
st.markdown(
    """
    <div class="hero-banner">
        <h1>🛒 UK Online Retail Segmentation &amp; Market Basket Analysis</h1>
        <p>Interactive analytics dashboard combining K-Means invoice segmentation and Apriori association rule mining on United Kingdom retail transactions (Dec 2010 – Dec 2011).</p>
        <div class="badge-row">
            <span class="hero-badge">📦 16,524 Modeled Invoices</span>
            <span class="hero-badge">🧩 K-Means Clustering (K = 3)</span>
            <span class="hero-badge">🔗 824,348 Apriori Rules</span>
            <span class="hero-badge">🛍️ 3,993 Unique Products</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# =========================================================
# SIDEBAR
# =========================================================
with st.sidebar:
    st.markdown("### ⚙️ Dashboard Controls")
    exclude_non_prod = st.toggle(
        "Exclude non-product items",
        value=True,
        help="Removes DOTCOM POSTAGE, POSTAGE, and MANUAL from product rankings.",
    )
    st.divider()
    st.markdown("### 📊 Data Cleaning Pipeline")
    st.markdown(
        "- **Raw Dataset:** `522,064` rows\n"
        "- **After Cleaning:** `514,848` rows\n"
        "- **UK Filtered:** `480,472` rows\n"
        "- **Valid Products:** `479,268` rows\n"
        "- **Modeled Baskets (>=2 items):** `16,524` invoices\n"
        f"- **Loaded Rules:** `{len(rules_df):,}`"
    )
    st.divider()
    st.caption("DMV Final Project • Statistics ITS")

# =========================================================
# TABS
# =========================================================
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "📊 Overview & EDA",
        "🎯 K-Means Segmentation",
        "🔗 Apriori Rules Explorer",
        "🛍️ Smart Bundling Simulator",
    ]
)

# =========================================================
# TAB 1: OVERVIEW & EDA
# =========================================================
with tab1:
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Clean UK Rows", "480,472")
    c2.metric("Valid Product Invoices", "17,933")
    c3.metric("Modeled Invoices", "16,524", help="Invoices with >= 2 unique valid products")
    c4.metric("Unique Products", "3,993")
    c5.metric("Valid Product Sales", "£8.77M")

    st.write("")
    col_trend, col_funnel = st.columns([2, 1])

    with col_trend:
        with st.container(border=True):
            st.subheader("Monthly Transaction & Revenue Trend")
            if not monthly_df.empty:
                months_list = list(monthly_df["Month"])
                start_m, end_m = st.select_slider(
                    "Filter month range:",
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
                        marker_color="#2563EB",
                        opacity=0.85,
                    ),
                    secondary_y=False,
                )
                fig_month.add_trace(
                    go.Scatter(
                        x=m_view["Month"],
                        y=m_view["Total_Sales"],
                        name="Total Sales (£)",
                        mode="lines+markers",
                        line=dict(color="#F97316", width=3),
                        marker=dict(size=7),
                    ),
                    secondary_y=True,
                )
                fig_month.update_layout(
                    template="plotly_white",
                    height=360,
                    hovermode="x unified",
                    margin=dict(l=10, r=10, t=20, b=10),
                    legend=dict(orientation="h", y=1.12),
                )
                fig_month.update_yaxes(title_text="Invoices", secondary_y=False)
                fig_month.update_yaxes(title_text="Sales (£)", secondary_y=True)
                st.plotly_chart(fig_month, use_container_width=True)

    with col_funnel:
        with st.container(border=True):
            st.subheader("Data Reduction Funnel")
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
                    marker={"color": ["#1E3A8A", "#2563EB", "#0EA5E9", "#10B981"]},
                )
            )
            fig_funnel.update_layout(
                template="plotly_white",
                height=425,
                margin=dict(l=10, r=10, t=10, b=10),
            )
            st.plotly_chart(fig_funnel, use_container_width=True)

    col_left, col_right = st.columns(2)

    with col_left:
        with st.container(border=True):
            st.subheader("Top Products Explorer")
            p_c1, p_c2 = st.columns([2, 1])
            metric_choice = p_c1.radio(
                "Rank by:",
                ["Invoice_Count", "Total_Quantity", "Total_Sales"],
                horizontal=True,
            )
            top_n = p_c2.slider("Top N:", 5, 25, 10)
            prod_search = st.text_input("Search product name:", placeholder="e.g., JUMBO BAG, REGENCY...")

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
                    color_continuous_scale="Blues",
                )
                fig_top.update_layout(
                    template="plotly_white",
                    height=400,
                    showlegend=False,
                    coloraxis_showscale=False,
                    margin=dict(l=10, r=10, t=10, b=10),
                    yaxis_title="",
                )
                st.plotly_chart(fig_top, use_container_width=True)

    with col_right:
        with st.container(border=True):
            st.subheader("Basket Size Distribution (Unique Items/Invoice)")
            if not basket_df.empty:
                bins = [0, 1, 2, 5, 10, 20, 50, 10000]
                labels = [
                    "1 Item (Excluded)",
                    "2 Items",
                    "3–5 Items",
                    "6–10 Items",
                    "11–20 Items",
                    "21–50 Items",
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
                    "#94A3B8" if "Excluded" in str(g) else "#2563EB"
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
                    height=475,
                    margin=dict(l=10, r=10, t=25, b=10),
                    xaxis_title="Unique Products per Invoice",
                    yaxis_title="Number of Invoices",
                )
                st.plotly_chart(fig_basket, use_container_width=True)

# =========================================================
# TAB 2: K-MEANS SEGMENTATION
# =========================================================
with tab2:
    with st.container(border=True):
        st.subheader("Optimal K Selection: Elbow Method (SSE) & Silhouette Score")
        if not eval_df.empty:
            fig_eval = make_subplots(specs=[[{"secondary_y": True}]])
            fig_eval.add_trace(
                go.Scatter(
                    x=eval_df["K"],
                    y=eval_df["SSE"],
                    name="SSE (Inertia)",
                    mode="lines+markers",
                    line=dict(color="#2563EB", width=3),
                    marker=dict(size=8),
                ),
                secondary_y=False,
            )
            fig_eval.add_trace(
                go.Scatter(
                    x=eval_df["K"],
                    y=eval_df["Silhouette_Score"],
                    name="Silhouette Score",
                    mode="lines+markers",
                    line=dict(color="#F97316", width=3, dash="dot"),
                    marker=dict(size=8),
                ),
                secondary_y=True,
            )
            fig_eval.add_vline(
                x=3,
                line_dash="dash",
                line_color="#10B981",
                annotation_text="Selected K = 3",
                annotation_position="top right",
            )
            fig_eval.update_layout(
                template="plotly_white",
                height=340,
                hovermode="x unified",
                margin=dict(l=10, r=10, t=25, b=10),
                legend=dict(orientation="h", y=1.12),
            )
            fig_eval.update_xaxes(title_text="Number of Clusters (K)", dtick=1)
            fig_eval.update_yaxes(title_text="SSE", secondary_y=False)
            fig_eval.update_yaxes(title_text="Silhouette Score", secondary_y=True)
            st.plotly_chart(fig_eval, use_container_width=True)

    st.subheader("Interactive Segment Inspector (K = 3)")
    sel_cluster = st.radio(
        "Highlight segment:",
        ["All Clusters", 0, 1, 2],
        format_func=lambda x: "All Clusters" if x == "All Clusters" else CLUSTER_LABELS[x],
        horizontal=True,
    )

    if sel_cluster != "All Clusters":
        title, desc, color = CLUSTER_INSIGHTS[sel_cluster]
        st.markdown(
            f"""
            <div class="strategy-card" style="border-left-color: {color};">
                <h4>{title}</h4>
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
        st.subheader("Interactive Cluster Scatter Plot (2D / 3D)")
        if not invoice_clusters_df.empty:
            ic = invoice_clusters_df.copy()
            if sel_cluster != "All Clusters":
                ic = ic[ic["Cluster"] == sel_cluster]
            ic["Segment"] = ic["Cluster"].map(CLUSTER_LABELS)
            sample_n = min(4000, len(ic))
            ic_sample = ic.sample(sample_n, random_state=42)

            s_col1, s_col2 = st.columns(2)
            view_dim = s_col1.radio("Plot Dimension:", ["2D View", "3D View"], horizontal=True)
            axis_mode = s_col2.radio(
                "Scale Mode:",
                ["Log Scale (Model Space)", "Original Scale (< 99th pct)"],
                horizontal=True,
            )

            if view_dim == "3D View":
                fig_sc = px.scatter_3d(
                    ic_sample,
                    x="Log_Total_Quantity" if "Log" in axis_mode else "Total_Quantity",
                    y="Log_Total_Transaction" if "Log" in axis_mode else "Total_Transaction",
                    z="Unique_Products",
                    color="Segment",
                    color_discrete_map=CLUSTER_COLORS,
                    hover_data=["BillNo", "Total_Quantity", "Total_Transaction"],
                    opacity=0.65,
                )
                fig_sc.update_layout(height=520, margin=dict(l=0, r=0, t=10, b=0))
            else:
                if "Log" in axis_mode:
                    fig_sc = px.scatter(
                        ic_sample,
                        x="Log_Total_Quantity",
                        y="Log_Total_Transaction",
                        color="Segment",
                        color_discrete_map=CLUSTER_COLORS,
                        hover_data=["BillNo", "Unique_Products", "Total_Quantity", "Total_Transaction"],
                        opacity=0.65,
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
                        opacity=0.65,
                    )
                fig_sc.update_layout(
                    template="plotly_white",
                    height=440,
                    margin=dict(l=10, r=10, t=10, b=10),
                )
            st.plotly_chart(fig_sc, use_container_width=True)

# =========================================================
# TAB 3: APRIORI ASSOCIATION RULES
# =========================================================
with tab3:
    if not apriori_eval_df.empty:
        with st.container(border=True):
            st.subheader("Apriori Performance Across Scopes & Minimum Support")
            e1, e2 = st.columns([1.2, 1])
            with e1:
                st.dataframe(apriori_eval_df, use_container_width=True, hide_index=True)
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
                    color_discrete_sequence=["#2563EB", "#0EA5E9", "#10B981"],
                )
                fig_eval_bar.update_layout(
                    template="plotly_white",
                    height=330,
                    margin=dict(l=10, r=10, t=10, b=10),
                )
                st.plotly_chart(fig_eval_bar, use_container_width=True)

    if not rules_df.empty:
        with st.container(border=True):
            st.subheader("Interactive Rules Filter & Search")
            f1, f2, f3, f4, f5 = st.columns([1.1, 1, 1.2, 1.2, 1.5])

            scopes = ["All_UK", "Cluster_0", "Cluster_1", "Cluster_2"]
            avail_scopes = [s for s in scopes if s in rules_df["Scope"].unique()]
            selected_scope = f1.selectbox("Scope / Segment", avail_scopes)

            sup_vals = sorted(
                [round(float(x), 2) for x in rules_df["min_support_setting"].dropna().unique()]
            )
            selected_sup = f2.selectbox("Min Support", sup_vals)
            min_conf = f3.slider("Min Confidence", 0.30, 1.00, 0.30, 0.05)
            min_lift = f4.slider("Min Lift", 1.0, 20.0, 1.0, 0.5)
            keyword = f5.text_input("Search Item Keyword:", placeholder="e.g., JUMBO, TEA, HERB")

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
            m2.metric("Avg Confidence", f"{filtered['confidence'].mean():.3f}" if len(filtered) else "0")
            m3.metric("Avg Lift", f"{filtered['lift'].mean():.2f}" if len(filtered) else "0")
            m4.metric("Max Lift", f"{filtered['lift'].max():.2f}" if len(filtered) else "0")

            if len(filtered) > 0:
                plot_df = filtered.head(3000) if len(filtered) > 3000 else filtered
                if len(filtered) > 3000:
                    st.caption(
                        f"Plotting top 3,000 rules by Lift out of {len(filtered):,} matched rules for smooth browser rendering."
                    )

                c_sc, c_bar = st.columns([1.2, 1])
                with c_sc:
                    fig_rules = px.scatter(
                        plot_df,
                        x="support",
                        y="confidence",
                        size="lift",
                        color="lift",
                        hover_data=["antecedents", "consequents", "lift"],
                        color_continuous_scale="Viridis",
                        title="Support vs Confidence (Size & Color = Lift)",
                    )
                    fig_rules.update_layout(template="plotly_white", height=380)
                    st.plotly_chart(fig_rules, use_container_width=True)

                with c_bar:
                    top_rules = filtered.head(10).copy()
                    top_rules["Rule"] = (
                        top_rules["antecedents"].str.slice(0, 22)
                        + " → "
                        + top_rules["consequents"].str.slice(0, 22)
                    )
                    fig_top_r = px.bar(
                        top_rules.sort_values("lift", ascending=True),
                        x="lift",
                        y="Rule",
                        orientation="h",
                        color="confidence",
                        color_continuous_scale="Teal",
                        title="Top 10 Rules by Lift",
                    )
                    fig_top_r.update_layout(
                        template="plotly_white",
                        height=380,
                        yaxis_title="",
                    )
                    st.plotly_chart(fig_top_r, use_container_width=True)

                st.dataframe(
                    filtered[["antecedents", "consequents", "support", "confidence", "lift"]].head(100),
                    use_container_width=True,
                    hide_index=True,
                )

                csv_bytes = filtered.head(5000).to_csv(index=False).encode("utf-8")
                st.download_button(
                    "⬇️ Download Filtered Rules (Top 5,000 CSV)",
                    data=csv_bytes,
                    file_name=f"apriori_rules_{selected_scope}_sup{selected_sup}.csv",
                    mime="text/csv",
                )
            else:
                st.info("No rules match the current filters. Try lowering Confidence/Lift or clearing the keyword.")

# =========================================================
# TAB 4: SMART BUNDLING SIMULATOR
# =========================================================
with tab4:
    if not rules_df.empty:
        st.subheader("🛍️ Interactive Basket & Cross-Sell Simulator")
        st.caption(
            "Select a customer segment and add one or more items to a virtual shopping basket to see real-time Apriori bundling recommendations."
        )

        b1, b2 = st.columns(2)
        scope_opts = [
            s for s in ["All_UK", "Cluster_0", "Cluster_1", "Cluster_2"]
            if s in rules_df["Scope"].unique()
        ]
        b_scope = b1.selectbox("Customer Segment", scope_opts, key="bundle_scope")

        sup_opts = sorted(
            [round(float(x), 2) for x in rules_df["min_support_setting"].dropna().unique()]
        )
        b_sup = b2.selectbox("Minimum Support Setting", sup_opts, key="bundle_sup")

        sub_r = rules_df[
            (rules_df["Scope"] == b_scope)
            & (np.isclose(rules_df["min_support_setting"], b_sup, atol=1e-4))
        ]

        if not sub_r.empty:
            # Extract individual unique items from antecedents
            single_items = sorted(
                {
                    item.strip()
                    for row in sub_r["antecedents"].dropna().unique()
                    for item in str(row).split(",")
                }
            )
            cart_items = st.multiselect(
                "Add items currently in the customer's basket:",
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
                # Exclude items already in the cart from recommendations
                matches = matches[
                    ~matches["consequents"].apply(
                        lambda c: any(ci == str(c).strip() for ci in cart_items)
                    )
                ]

                if not matches.empty:
                    top3 = matches.head(3)
                    st.markdown("#### 🌟 Top Recommended Add-On Products")
                    rc_cols = st.columns(len(top3))
                    for idx, (_, row) in enumerate(top3.iterrows()):
                        with rc_cols[idx]:
                            st.metric(
                                label=f"Recommendation #{idx + 1}",
                                value=f"Lift {row['lift']:.2f}x",
                                delta=f"Conf {row['confidence'] * 100:.1f}%",
                            )
                            st.markdown(f"**{row['consequents']}**")
                            st.caption(f"Triggered by: `{row['antecedents']}`")

                    fig_rec = px.bar(
                        matches.head(12).sort_values("lift", ascending=True),
                        x="lift",
                        y="consequents",
                        orientation="h",
                        color="confidence",
                        color_continuous_scale="Blues",
                        title="Top Co-Purchased Products Ranked by Lift",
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
                    st.info("No additional product recommendations found for this combination.")
            else:
                st.info("Select at least 1 product above to generate bundling recommendations.")
        else:
            st.info(
                "No rules found for this segment and minimum support setting (e.g., Cluster 2 has 0 rules at min_support >= 0.02)."
            )