import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import openai
import json


def generate_code(plot_plan, semantic_json, datasets, api_key):
    """
    Generate Python code for one plot

    Args:
        plot_plan: one plot plan dict
        semantic_json: full semantic JSON dict
        datasets: dict of DataFrames
        api_key: OpenAI API key

    Returns:
        code string
    """
    openai.api_key = api_key

    # Find attributes for this table
    table_name = plot_plan.get("table", "")
    relevant_attrs = []

    for entity in semantic_json.get("entities", []):
        if entity.get("table") == table_name:
            relevant_attrs = entity.get("attributes", [])
            break

    # If join, get attrs from both tables
    if plot_plan.get("join"):
        left_t = plot_plan["join"].get("left", "")
        right_t = plot_plan["join"].get("right", "")
        relevant_attrs = []
        for entity in semantic_json.get("entities", []):
            if entity.get("table") in [left_t, right_t]:
                relevant_attrs.extend(entity.get("attributes", []))

    available_tables = list(datasets.keys())

    prompt = f"""
I have a dictionary `datasets` with tables: {available_tables}
Access: df = datasets['table_name']

Columns:
{json.dumps(relevant_attrs, indent=2)}

Generate code for:
{json.dumps(plot_plan, indent=2)}

Rules:
- df = datasets['table_name']
- If join: df = datasets['left'].merge(datasets['right'], left_on='c1', right_on='c2', how='inner')
- For CASE WHEN: df['col'] = (df['x'] == 'val').astype(int)
- fig, ax = plt.subplots(figsize=(10, 6))
- histogram: data = df['col'].dropna().values then ax.hist(data, bins=30, color='steelblue', edgecolor='black')
- boxplot: data = df['col'].dropna().values then ax.boxplot(data, vert=True, patch_artist=True)
- heatmap: numeric = df.select_dtypes(include=[np.number]) then sns.heatmap(numeric.corr(), annot=True, ax=ax)
- bar_chart count: df['col'].value_counts().head(10).plot(kind='bar', ax=ax)
- grouped_bar: df.groupby('x')['y'].agg().plot(kind='bar', ax=ax)
- Always ax.set_title(), ax.set_xlabel(), ax.set_ylabel()
- fig.tight_layout()
- Do NOT call plt.show()
- Return ONLY Python code
- No markdown
"""

    response = openai.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[
            {
                "role": "system",
                "content": "Return only Python code. No markdown."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.1,
        max_tokens=2048
    )

    code = response.choices[0].message.content

    if "```python" in code:
        code = code.split("```python")[1]
    if "```" in code:
        code = code.split("```")[0]

    return code.strip()


def fix_code(code):
    """
    Fix common LLM code mistakes

    Args:
        code: raw code string from LLM

    Returns:
        fixed code string
    """
    fixed = code

    # Fix correlation on full df
    fixed = fixed.replace(
        "df.corr()",
        "df.select_dtypes(include=[np.number]).corr()"
    )

    # Remove plt.show() — streamlit uses st.pyplot()
    fixed = fixed.replace("plt.show()", "")

    # If code uses 'ax' but never defines it, prepend fig/ax creation
    if "ax" in fixed and "plt.subplots" not in fixed:
        fixed = "fig, ax = plt.subplots(figsize=(10, 6))\n" + fixed

    # Truncate x-axis tick labels with '...' if there are more than 20 values
    truncate_snippet = """
# Truncate long x-axis tick labels
_labels = [l.get_text() for l in ax.get_xticklabels()]
if len(_labels) > 20:
    ax.set_xticks(ax.get_xticks())
    ax.set_xticklabels([l[:12] + '...' if len(l) > 12 else l for l in _labels],
                       rotation=45, ha='right', fontsize=8)
else:
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
"""
    fixed = fixed + truncate_snippet

    return fixed


def execute_code(code, datasets):
    """
    Execute code and return the figure

    Args:
        code: Python code string
        datasets: dict of DataFrames

    Returns:
        matplotlib figure
    """
    local_vars = {
        "datasets": datasets,
        "pd": pd,
        "np": np,
        "plt": plt,
        "sns": sns,
    }

    exec(code, local_vars)

    # Get figure — either from local_vars or current figure
    fig = local_vars.get("fig", plt.gcf())
    return fig