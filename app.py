import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json

from layers import input_layer
from layers import semantic_layer
from layers import intelligent_layer
from layers import execution_layer
from layers import embedding_layer


# ─────────────────────────────────────
# Page Config
# ─────────────────────────────────────
st.set_page_config(page_title="EDA with GenAI", layout="wide")
st.title("📊 Automated EDA with Generative AI")


# ─────────────────────────────────────
# Sidebar
# ─────────────────────────────────────
api_key = st.sidebar.text_input("OpenAI API Key", type="password")


# ─────────────────────────────────────
# Session State
# ─────────────────────────────────────
if "datasets" not in st.session_state:
    st.session_state.datasets = {}
if "plan" not in st.session_state:
    st.session_state.plan = None
if "embedded_datasets" not in st.session_state:
    st.session_state.embedded_datasets = None
if "semantics_entities_text" not in st.session_state:
    st.session_state.semantics_entities_text = json.dumps({
        "entities": [
            {
                "name": "example_table",
                "table": "example_table",
                "role": "fact",
                "grain": "one row per record",
                "description": "Replace this or click Auto-Generate",
                "attributes": [
                    {"name": "id", "data_type": "integer", "semantic_type": "id",
                     "cardinality": "high", "nullable": False,
                     "description": "Unique identifier"},
                    {"name": "price", "data_type": "decimal", "semantic_type": "measure",
                     "cardinality": "high", "nullable": True,
                     "description": "Price value"},
                    {"name": "category", "data_type": "string", "semantic_type": "category",
                     "cardinality": "low", "nullable": False,
                     "description": "Item category"}
                ]
            }
        ],
        "relationships": []
    }, indent=2)

if "semantics_metrics_text" not in st.session_state:
    st.session_state.semantics_metrics_text = json.dumps([
        {"name": "avg_price", "entity": "example_table",
         "expression": "price", "aggregation": "mean",
         "description": "Average price by category"}
    ], indent=2)

if "user_metrics_input" not in st.session_state:
    st.session_state.user_metrics_input = ""


# ─────────────────────────────────────
# STEP 1: Upload CSV Files
# ─────────────────────────────────────
st.header("Step 1: Upload CSV Files")

uploaded_files = st.file_uploader(
    "Upload one or more CSV files",
    type=["csv"],
    accept_multiple_files=True
)

if uploaded_files:
    st.session_state.datasets = input_layer.load_multiple_csvs(uploaded_files)
    st.session_state.embedded_datasets = None  # reset on new upload
    st.success(f"Loaded {len(st.session_state.datasets)} datasets")

    for name, df in st.session_state.datasets.items():
        with st.expander(f"📄 {name} — {df.shape[0]} rows × {df.shape[1]} columns"):
            st.dataframe(df.head(10))


# ─────────────────────────────────────
# STEP 2: Column Stats + Semantic JSON
# ─────────────────────────────────────
st.header("Step 2: Column Analysis & Semantic JSON")

if st.session_state.datasets:

    # Column stats
    all_stats, stats_text = semantic_layer.get_column_stats(st.session_state.datasets)

    with st.expander("📋 Column Statistics", expanded=False):
        for table_name, columns in all_stats.items():
            st.subheader(table_name)
            rows = []
            for col_name, stats in columns.items():
                rows.append({
                    "Column": col_name,
                    "Dtype": stats["dtype"],
                    "Null Count": stats["null_count"],
                    "Null %": stats["null_pct"],
                    "Unique Count": stats["unique_count"],
                    "Unique %": stats["unique_pct"]
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True)

    # Auto-generate button
    if st.button("🤖 Auto-Generate Semantic JSON"):
        if not api_key:
            st.error("Please enter OpenAI API key in sidebar")
        else:
            # Embed datasets first if not already done
            if st.session_state.embedded_datasets is None:
                with st.spinner("Embedding sample data (100 rows per dataset)..."):
                    try:
                        st.session_state.embedded_datasets = embedding_layer.embed_datasets(
                            st.session_state.datasets, api_key
                        )
                    except Exception as e:
                        st.warning(f"Embedding failed, proceeding without sample context: {e}")
                        st.session_state.embedded_datasets = {}

            with st.spinner("Generating semantic JSON..."):
                try:
                    entities_json, metrics_json = semantic_layer.generate_semantic_json(
                        st.session_state.datasets,
                        stats_text,
                        api_key,
                        embedded_datasets=st.session_state.embedded_datasets
                    )
                    st.session_state.semantics_entities_text = entities_json
                    st.session_state.semantics_metrics_text = metrics_json
                    st.success("✅ Generated! Edit below if needed.")
                    st.rerun()
                except Exception as e:
                    st.error(f"Failed: {e}")

    # Editable Semantic JSON (entities + relationships)
    st.subheader("Semantic JSON (edit if needed)")
    edited_entities = st.text_area(
        "Entities & Relationships",
        value=st.session_state.semantics_entities_text,
        height=400
    )
    if edited_entities != st.session_state.semantics_entities_text:
        st.session_state.semantics_entities_text = edited_entities
    try:
        json.loads(edited_entities)
        st.success("✅ Valid JSON")
    except json.JSONDecodeError as e:
        st.error(f"❌ Invalid JSON: {e}")

    # Editable Metrics JSON
    st.subheader("Metrics (edit if needed)")

    st.markdown("**Describe your metrics in plain English (one per line, numbered):**")
    st.caption("Example:\n1. Average price per room type\n2. Total number of reviews per neighbourhood\n3. Percentage of superhosts")
    user_metrics_input = st.text_area(
        "Your metrics",
        value=st.session_state.user_metrics_input,
        height=150,
        placeholder="1. Average price per room type\n2. Total reviews per neighbourhood\n3. Count of listings by host"
    )
    if user_metrics_input != st.session_state.user_metrics_input:
        st.session_state.user_metrics_input = user_metrics_input

    if st.button("🤖 Auto-Generate Metrics"):
        if not api_key:
            st.error("Please enter OpenAI API key in sidebar")
        elif not st.session_state.user_metrics_input.strip():
            st.error("Please describe the metrics you want above")
        else:
            # Validate that entities JSON reflects actual uploaded datasets
            try:
                entities_parsed = json.loads(st.session_state.semantics_entities_text)
                entity_names = [e.get("name") for e in entities_parsed.get("entities", [])]
                dataset_names = list(st.session_state.datasets.keys())
                if not any(name in dataset_names for name in entity_names):
                    st.error("⚠️ Semantic JSON still has placeholder data. Please click **Auto-Generate Semantic JSON** first.")
                    st.stop()
            except json.JSONDecodeError:
                st.error("❌ Semantic JSON is invalid. Please fix or regenerate it.")
                st.stop()

            # Embed datasets if not done yet
            if st.session_state.embedded_datasets is None:
                with st.spinner("Embedding sample data (100 rows per dataset)..."):
                    try:
                        st.session_state.embedded_datasets = embedding_layer.embed_datasets(
                            st.session_state.datasets, api_key
                        )
                    except Exception as e:
                        st.warning(f"Embedding failed, proceeding without sample context: {e}")
                        st.session_state.embedded_datasets = {}

            # Build sample context from user's metric lines
            sample_context = None
            if st.session_state.embedded_datasets:
                try:
                    query_lines = [
                        l.strip() for l in st.session_state.user_metrics_input.splitlines()
                        if l.strip()
                    ]
                    sample_context = embedding_layer.build_context_for_queries(
                        st.session_state.embedded_datasets, query_lines, api_key, top_k=3
                    )
                except Exception as e:
                    st.warning(f"Sample context retrieval failed: {e}")

            with st.spinner("Generating metrics..."):
                try:
                    metrics_json = semantic_layer.generate_metrics_json(
                        st.session_state.semantics_entities_text,
                        st.session_state.user_metrics_input,
                        api_key,
                        sample_context=sample_context
                    )
                    st.session_state.semantics_metrics_text = metrics_json
                    st.success("✅ Generated! Edit below if needed.")
                    st.rerun()
                except Exception as e:
                    st.error(f"Failed: {e}")

    edited_metrics = st.text_area(
        "Metrics",
        value=st.session_state.semantics_metrics_text,
        height=300
    )
    if edited_metrics != st.session_state.semantics_metrics_text:
        st.session_state.semantics_metrics_text = edited_metrics
    try:
        json.loads(edited_metrics)
        st.success("✅ Valid JSON")
    except json.JSONDecodeError as e:
        st.error(f"❌ Invalid JSON: {e}")


# ─────────────────────────────────────
# STEP 3: Generate Plan & Plots
# ─────────────────────────────────────
st.header("Step 3: Generate EDA")

if st.button("🚀 Submit — Generate Plan & Plots", type="primary"):

    # Validate
    if not st.session_state.datasets:
        st.error("Upload CSV files first")
        st.stop()
    if not api_key:
        st.error("Enter API key in sidebar")
        st.stop()
    if not st.session_state.semantics_entities_text or not st.session_state.semantics_metrics_text:
        st.error("Generate semantic JSON first")
        st.stop()

    try:
        entities_part = json.loads(st.session_state.semantics_entities_text)
        metrics_part = json.loads(st.session_state.semantics_metrics_text)
        semantics = {
            "entities": entities_part.get("entities", []),
            "relationships": entities_part.get("relationships", []),
            "metrics": metrics_part
        }
    except json.JSONDecodeError as e:
        st.error(f"Invalid JSON: {e}")
        st.stop()

    datasets = st.session_state.datasets

    # Embed datasets (skip if already embedded for current datasets)
    if st.session_state.embedded_datasets is None:
        with st.spinner("Embedding sample data (100 rows per dataset)..."):
            try:
                st.session_state.embedded_datasets = embedding_layer.embed_datasets(
                    datasets, api_key
                )
            except Exception as e:
                st.warning(f"Embedding failed, proceeding without sample context: {e}")
                st.session_state.embedded_datasets = {}

    # Build sample context
    sample_context = None
    if st.session_state.embedded_datasets:
        try:
            sample_context = embedding_layer.build_sample_context(
                st.session_state.embedded_datasets,
                semantics.get("metrics", []),
                api_key
            )
        except Exception as e:
            st.warning(f"Sample context retrieval failed: {e}")

    # Create plan
    with st.spinner("Creating plan..."):
        try:
            plan = intelligent_layer.create_plan(semantics, api_key, sample_context)
            st.session_state.plan = plan
        except Exception as e:
            st.error(f"Plan failed: {e}")
            st.stop()

    # Show plan + plots
    left_col, right_col = st.columns([1, 2])

    with left_col:
        st.subheader("📋 Plan")
        for i, p in enumerate(plan):
            with st.expander(f"{i+1}. {p.get('title', 'Untitled')}", expanded=True):
                st.write(f"**Type:** {p.get('plot_type')}")
                st.write(f"**Table:** {p.get('table')}")
                if p.get('join'):
                    st.write(f"**Join:** {p['join']}")
                if p.get('metric_name'):
                    st.write(f"**Metric:** {p['metric_name']}")
                st.write(f"**Reason:** {p.get('reason')}")

    with right_col:
        st.subheader("📊 Plots")

        for i, plot_plan in enumerate(plan):
            with st.spinner(f"Rendering: {plot_plan.get('title', f'Plot {i+1}')}..."):
                try:
                    # Generate code
                    code = execution_layer.generate_code(
                        plot_plan, semantics, datasets, api_key
                    )
                    code = execution_layer.fix_code(code)

                    # Execute
                    fig = execution_layer.execute_code(code, datasets)
                    with st.container(height=500):
                        st.pyplot(fig, use_container_width=True)
                    plt.close(fig)

                    # Explanation
                    if plot_plan.get("explanation"):
                        st.info(plot_plan["explanation"])

                    # Show code
                    with st.expander(f"💻 Code: {plot_plan.get('title', '')}"):
                        st.code(code, language="python")

                except Exception as e:
                    st.error(f"Plot {i+1} failed: {e}")
                    plt.close("all")