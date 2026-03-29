import openai
import json


def create_plan(semantic_json, api_key, sample_context=None):
    """
    Send semantic JSON to LLM to create a plot plan

    Args:
        semantic_json: parsed semantic JSON dict
        api_key: OpenAI API key

    Returns:
        list of plot plan dicts
    """
    openai.api_key = api_key

    num_metrics = len(semantic_json.get("metrics", []))

    sample_section = f"""
## SAMPLE DATA (retrieved via embedding similarity per metric)

{sample_context}
""" if sample_context else ""

    prompt = f"""
I am giving you a semantic model of my data in JSON format.

{json.dumps(semantic_json, indent=2)}
{sample_section}
Explanation:

1. "entities" — each is a TABLE.
   - "attributes" inside each entity are the COLUMNS.
   - Each attribute has "semantic_type":
       "id" → NEVER plot
       "measure" → numeric, use for Y axis / aggregation / histogram / boxplot
       "category" → use for X axis / groupby / hue / bar chart
       "time" → date column for time series
       "url" → NEVER plot
       "text" → NEVER plot
       "boolean" → treat as category

2. "relationships" — how tables join.
   - "join_key": column in "from" table
   - "target_key": column in "to" table

3. "sample_data" — representative rows retrieved from the actual dataset, relevant to each metric.
   Use these to understand real category values, numeric ranges, and data patterns.
   This will help you pick the right x-axis column, groupings, and aggregation bins.

4. "metrics" — EXACT calculations to visualize.
   - "expression": column or expression
   - "aggregation": sum, mean, count, avg
   - "description": read carefully to decide chart type
   There are EXACTLY {num_metrics} metrics. Generate EXACTLY {num_metrics} plots — one per metric, no more, no less.

Rules:
- count → bar chart
- sum/mean → grouped bar
- CASE WHEN → compute in pandas then plot
- measure with high cardinality → histogram
- NEVER plot id, url, text columns

Return JSON array:
[
  {{
    "plot_type": "histogram | boxplot | scatter | bar_chart | grouped_bar | heatmap",
    "table": "table_name",
    "join": null or {{"left": "t1", "right": "t2", "left_on": "c1", "right_on": "c2"}},
    "x": "col or null",
    "y": "col or null",
    "aggregation": "sum | mean | count | null",
    "metric_name": "which metric or null",
    "title": "title",
    "reason": "why this chart was chosen",
    "explanation": "2-3 sentences explaining what this chart shows, what pattern or insight the user should look for, and why it matters"
  }}
]

Return ONLY JSON array.
"""

    response = openai.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[
            {
                "role": "system",
                "content": "Return only valid JSON array. No markdown."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.2,
        max_tokens=4096
    )

    raw = response.choices[0].message.content
    if "```json" in raw:
        raw = raw.split("```json")[1]
    if "```" in raw:
        raw = raw.split("```")[0]

    return json.loads(raw.strip())