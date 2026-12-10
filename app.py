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
)

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
NON_PRODUCTS = ["DOTCOM POSTAGE", "POSTAGE", "MANUAL"]

CLUSTER_LABELS = {
    0: "Cluster 0 — Medium Baskets",
    1: "Cluster 1 — Large / Wholesale Baskets",
    2: "Cluster 2 — Small Retail Baskets",
}

CLUSTER_COLORS = {
    "Cluster 0 — Medium Baskets": "#2E86AB",
    "Cluster 1 — Large / Wholesale Baskets": "#E07A5F",
    "Cluster 2 — Small Retail Baskets": "#3D9970",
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


summary_df = load_csv("summary.csv")
monthly_df = load_csv("monthly_summary.csv")
product_df = load_csv("product_summary.csv")
basket_df = load_csv("basket_size.csv")
eval_df = load_csv("kmeans_eval.csv")
cluster_summary_df = load_csv("cluster_summary.csv")
invoice_clusters_df = load_csv("invoice_clusters.csv")
apriori_eval_df = load_csv("apriori_evaluation.csv")
rules_summary_df = load_csv("rules_summary.csv")
rules_df = load_rules()

# Header
st.title("Online Retail Transaction Segmentation & Market Basket Analysis")
st.caption(
    "United Kingdom Online Retail Dataset (Dec 2010 – Dec 2011) | "
    "K-Means Clustering & Apriori Association Rule Mining"
)

# Sidebar
with st.sidebar:
    st.header("Dashboard Controls")
    exclude_non_prod = st.checkbox(
        "Exclude non-product entries (DOTCOM POSTAGE, POSTAGE, MANUAL)",
        value=True,
    )
    st.divider()
    st.markdown(
        "**Pipeline Summary**\n"
        "- Raw rows: `522,064`\n"
        "- Clean UK rows: `480,472`\n"
        "- Valid product rows: `479,268`\n"
        "- Multi-item UK invoices (modeled): `16,524`\n"
        "- Unique valid products: `3,993`\n"
        f"- Total Apriori rules loaded: `{len(rules_df):,}`"
    )

# Tabs
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "1. Overview & EDA",
        "2. K-Means Segmentation",
        "3. Apriori Association Rules",
        "4. Product Bundling Explorer",
    ]
)

# =========================================================
# TAB 1: OVERVIEW & EDA
# =========================================================
with tab1:
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Clean UK Rows", "480,472")
    c2.metric("Valid Product Invoices", "17,933")
    c3.metric("Modeled Invoices (>=2 items)", "16,524")
    c4.metric("Unique Products", "3,993")
    c5.metric("Valid Product Sales", "£8.77M")

    st.subheader("Monthly Transaction & Revenue Trend")
    if not monthly_df.empty:
        fig_month = make_subplots(specs=[[{"secondary_y": True}]])
        fig_month.add_trace(
            go.Bar(
                x=monthly_df["Month"],
                y=monthly_df["Total_Transactions"],
                name="Transactions",
                marker_color="#2E86AB",
                opacity=0.85,
            ),
            secondary_y=False,
        )
        fig_month.add_trace(
            go.Scatter(
                x=monthly_df["Month"],
                y=monthly_df["Total_Sales"],
                name="Total Sales (£)",
                mode="lines+markers",
                line=dict(color="#E07A5F", width=3),
            ),
            secondary_y=True,
        )
        fig_month.update_layout(
            height=380,
            margin=dict(l=20, r=20, t=30, b=20),
            legend=dict(orientation="h", y=1.12),
        )
        fig_month.update_yaxes(title_text="Number of Invoices", secondary_y=False)
        fig_month.update_yaxes(title_text="Total Sales (£)", secondary_y=True)
        st.plotly_chart(fig_month, use_container_width=True)

    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Top 10 Products")
        metric_choice = st.radio(
            "Rank products by:",
            ["Invoice_Count", "Total_Quantity", "Total_Sales"],
            horizontal=True,
        )
        if not product_df.empty:
            p_view = product_df.copy()
            if exclude_non_prod:
                p_view = p_view[~p_view["Itemname"].isin(NON_PRODUCTS)]
            top10 = p_view.sort_values(metric_choice, ascending=False).head(10)
            fig_top = px.bar(
                top10.sort_values(metric_choice, ascending=True),
                x=metric_choice,
                y="Itemname",
                orientation="h",
                color=metric_choice,
                color_continuous_scale="Blues",
            )
            fig_top.update_layout(
                height=420,
                showlegend=False,
                coloraxis_showscale=False,
                margin=dict(l=10, r=10, t=10, b=10),
                yaxis_title="",
            )
            st.plotly_chart(fig_top, use_container_width=True)

    with col_right:
        st.subheader("Basket Size Distribution (Unique Items per Invoice)")
        if not basket_df.empty:
            bins = [0, 1, 2, 5, 10, 20, 50, 10000]
            labels = [
                "1 Item",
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
            fig_basket = px.bar(
                b_grouped,
                x="Group",
                y="Number_of_Invoices",
                text="Number_of_Invoices",
                color_discrete_sequence=["#4C72B0"],
            )
            fig_basket.update_traces(textposition="outside")
            fig_basket.update_layout(
                height=420,
                margin=dict(l=10, r=10, t=20, b=10),
                xaxis_title="Unique Products per Invoice",
                yaxis_title="Number of Invoices",
            )
            st.plotly_chart(fig_basket, use_container_width=True)

# =========================================================
# TAB 2: K-MEANS SEGMENTATION
# =========================================================
with tab2:
    st.subheader("Optimal Cluster Selection (Elbow Method & Silhouette Score)")
    if not eval_df.empty:
        fig_eval = make_subplots(specs=[[{"secondary_y": True}]])
        fig_eval.add_trace(
            go.Scatter(
                x=eval_df["K"],
                y=eval_df["SSE"],
                name="SSE (Inertia)",
                mode="lines+markers",
                line=dict(color="#2E86AB", width=3),
            ),
            secondary_y=False,
        )
        fig_eval.add_trace(
            go.Scatter(
                x=eval_df["K"],
                y=eval_df["Silhouette_Score"],
                name="Silhouette Score",
                mode="lines+markers",
                line=dict(color="#E07A5F", width=3, dash="dot"),
            ),
            secondary_y=True,
        )
        fig_eval.add_vline(x=3, line_dash="dash", line_color="green")
        fig_eval.update_layout(
            height=350,
            margin=dict(l=20, r=20, t=30, b=20),
            legend=dict(orientation="h", y=1.12),
        )
        fig_eval.update_xaxes(title_text="Number of Clusters (K)", dtick=1)
        fig_eval.update_yaxes(title_text="SSE", secondary_y=False)
        fig_eval.update_yaxes(title_text="Silhouette Score", secondary_y=True)
        st.plotly_chart(fig_eval, use_container_width=True)

    st.subheader("Cluster Profile Summary (K = 3)")
    if not cluster_summary_df.empty:
        cs = cluster_summary_df.copy()
        cs["Segment"] = cs["Cluster"].map(CLUSTER_LABELS)
        cols = ["Cluster", "Segment"] + [
            c for c in cs.columns if c not in ("Cluster", "Segment")
        ]
        st.dataframe(cs[cols], use_container_width=True, hide_index=True)

    st.subheader("Invoice Cluster Visualization")
    if not invoice_clusters_df.empty:
        ic = invoice_clusters_df.copy()
        ic["Segment"] = ic["Cluster"].map(CLUSTER_LABELS)
        sample_n = min(4000, len(ic))
        ic_sample = ic.sample(sample_n, random_state=42)

        axis_mode = st.radio(
            "Scale mode:",
            ["Log Scale (Model Space)", "Original Scale (Filtered < 99th pct)"],
            horizontal=True,
        )
        if axis_mode == "Log Scale (Model Space)":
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
        fig_sc.update_layout(height=440, margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fig_sc, use_container_width=True)

# =========================================================
# TAB 3: APRIORI ASSOCIATION RULES
# =========================================================
with tab3:
    if not apriori_eval_df.empty:
        st.subheader("Apriori Evaluation Across Scopes & Minimum Support")
        st.dataframe(apriori_eval_df, use_container_width=True, hide_index=True)

        fig_eval_bar = px.bar(
            apriori_eval_df,
            x="Scope",
            y="Rules_After_Lift",
            color=apriori_eval_df["Min_Support"].astype(str),
            barmode="group",
            log_y=True,
            text="Rules_After_Lift",
            labels={"color": "Min Support", "Rules_After_Lift": "Total Rules (Log Scale)"},
            title="Generated Rules by Scope and Minimum Support (Log Scale)",
        )
        fig_eval_bar.update_layout(height=360, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig_eval_bar, use_container_width=True)

    if rules_df.empty:
        st.warning("`rules_mba.csv.gz` not found in `data/`.")
    else:
        st.subheader("Filter Apriori Association Rules")
        f1, f2, f3, f4 = st.columns(4)

        scopes = ["All_UK", "Cluster_0", "Cluster_1", "Cluster_2"]
        avail_scopes = [s for s in scopes if s in rules_df["Scope"].unique()]
        selected_scope = f1.selectbox("Scope / Segment", avail_scopes)

        sup_vals = sorted(
            [round(float(x), 2) for x in rules_df["min_support_setting"].dropna().unique()]
        )
        selected_sup = f2.selectbox("Min Support Setting", sup_vals)
        min_conf = f3.slider("Minimum Confidence", 0.30, 1.00, 0.30, 0.05)
        min_lift = f4.slider("Minimum Lift", 1.0, 20.0, 1.0, 0.5)

        filtered = rules_df[
            (rules_df["Scope"] == selected_scope)
            & (np.isclose(rules_df["min_support_setting"], selected_sup, atol=1e-4))
            & (rules_df["confidence"] >= min_conf)
            & (rules_df["lift"] >= min_lift)
        ].sort_values("lift", ascending=False)

        m1, m2, m3 = st.columns(3)
        m1.metric("Rules Matched", f"{len(filtered):,}")
        m2.metric("Avg Confidence", f"{filtered['confidence'].mean():.3f}" if len(filtered) else "0")
        m3.metric("Max Lift", f"{filtered['lift'].max():.2f}" if len(filtered) else "0")

        if len(filtered) > 0:
            plot_df = filtered.head(3000) if len(filtered) > 3000 else filtered
            if len(filtered) > 3000:
                st.caption(
                    f"Showing top 3,000 rules by Lift on the scatter plot out of {len(filtered):,} matched rules for smooth rendering."
                )

            fig_rules = px.scatter(
                plot_df,
                x="support",
                y="confidence",
                size="lift",
                color="lift",
                hover_data=["antecedents", "consequents", "lift"],
                color_continuous_scale="Viridis",
                title="Support vs Confidence (sized & colored by Lift)",
            )
            fig_rules.update_layout(height=380)
            st.plotly_chart(fig_rules, use_container_width=True)

            st.subheader("Top Rules Table (Top 100 by Lift)")
            st.dataframe(
                filtered[["antecedents", "consequents", "support", "confidence", "lift"]].head(100),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No rules match the current filter thresholds. Try lowering Confidence or Lift.")

# =========================================================
# TAB 4: PRODUCT BUNDLING EXPLORER
# =========================================================
with tab4:
    if rules_df.empty:
        st.warning("`rules_mba.csv.gz` not found in `data/`.")
    else:
        st.subheader("Explore Product Pairs for Store Bundling")
        b1, b2 = st.columns(2)
        scope_opts = [
            s for s in ["All_UK", "Cluster_0", "Cluster_1", "Cluster_2"]
            if s in rules_df["Scope"].unique()
        ]
        b_scope = b1.selectbox("Select Segment", scope_opts, key="bundle_scope")

        sup_opts = sorted(
            [round(float(x), 2) for x in rules_df["min_support_setting"].dropna().unique()]
        )
        b_sup = b2.selectbox("Min Support Setting", sup_opts, key="bundle_sup")

        sub_r = rules_df[
            (rules_df["Scope"] == b_scope)
            & (np.isclose(rules_df["min_support_setting"], b_sup, atol=1e-4))
        ]

        if not sub_r.empty:
            item_choices = sorted(sub_r["antecedents"].dropna().unique())
            chosen_item = st.selectbox("If a customer buys:", item_choices)
            matches = (
                sub_r[sub_r["antecedents"] == chosen_item]
                .sort_values(["lift", "confidence"], ascending=False)
                .drop_duplicates(subset=["consequents"])
            )
            st.markdown(f"**Top items frequently bought with `{chosen_item}`:**")
            st.dataframe(
                matches[["consequents", "support", "confidence", "lift"]].head(15),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No rules found for this segment and minimum support setting (e.g., Cluster 2 has 0 rules at min_support >= 0.02).")
