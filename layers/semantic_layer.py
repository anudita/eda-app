import pandas as pd
import numpy as np
import openai
import json


def get_column_cardinality(df, column):
    """Get unique count and percentage of unique records for a column"""
    cardinality = len(df[column].unique())
    percentage = round((cardinality / len(df)) * 100, 2)
    return cardinality, percentage


def get_null_cols_count(df, column):
    """Get null count and percentage of null records for a column"""
    null_records = df[column].isnull().sum()
    percentage = round((null_records / len(df)) * 100, 2)
    return null_records, percentage


def get_column_stats(datasets):
    """
    Get null and cardinality stats for all columns in all tables

    Args:
        datasets: dict of {"name": DataFrame}

    Returns:
        all_stats: dict of stats per table per column
        stats_text: formatted string for LLM
    """
    all_stats = {}
    stats_text = ""

    for table_name, df in datasets.items():
        all_stats[table_name] = {}
        stats_text += f"\nTable: {table_name} ({len(df)} rows, {len(df.columns)} columns)\n"
        stats_text += "-" * 50 + "\n"

        for column in df.columns:
            null_count, null_pct = get_null_cols_count(df, column)
            unique_count, unique_pct = get_column_cardinality(df, column)
            dtype = str(df[column].dtype)

            all_stats[table_name][column] = {
                "dtype": dtype,
                "null_count": null_count,
                "null_pct": null_pct,
                "unique_count": unique_count,
                "unique_pct": unique_pct
            }

            stats_text += (
                f"Column: {column} | "
                f"dtype: {dtype} | "
                f"NULL COUNT: {null_count} ({null_pct}%) | "
                f"UNIQUE COUNT: {unique_count} ({unique_pct}%)\n"
            )

    return all_stats, stats_text


def _generate_entity_json(table_name, df, api_key, sample_rows=None):
    """
    Generate semantic JSON for ONE table

    Args:
        table_name: name of the table
        df: DataFrame
        api_key: OpenAI API key
        sample_rows: list of row text strings from embedding layer (optional)

    Returns:
        dict with entity and metrics
    """
    openai.api_key = api_key

    # Build stats for this table only
    table_stats = f"Table: {table_name} ({len(df)} rows, {len(df.columns)} columns)\n"
    table_stats += "-" * 50 + "\n"

    for column in df.columns:
        null_count, null_pct = get_null_cols_count(df, column)
        unique_count, unique_pct = get_column_cardinality(df, column)
        dtype = str(df[column].dtype)

        table_stats += (
            f"Column: {column} | "
            f"dtype: {dtype} | "
            f"NULL COUNT: {null_count} ({null_pct}%) | "
            f"UNIQUE COUNT: {unique_count} ({unique_pct}%)\n"
        )

    sample_section = ""
    if sample_rows:
        rows_text = "\n".join([f"  {r[:200]}" for r in sample_rows])
        sample_section = f"""
## SAMPLE DATA (representative rows from the actual dataset)
Use these to understand real column values, categories, and data patterns
when classifying semantic types and writing descriptions.

{rows_text}

"""

    prompt = f"""
I have ONE table. Here are its column statistics:

{table_stats}
{sample_section}

Generate a JSON object for this table with this EXACT structure:
{{
    "entity": {{
        "name": "{table_name}",
        "table": "{table_name}",
        "role": "fact or dimension",
        "grain": "one row per ...",
        "description": "what this table contains",
        "attributes": [
            {{
                "name": "column_name",
                "data_type": "integer|decimal|string|boolean|date",
                "semantic_type": "id|measure|category|time|text|url|boolean",
                "cardinality": "high|medium|low",
                "nullable": true or false,
                "description": "what this column contains"
            }}
        ]
    }},
    "metrics": [
        {{
            "name": "metric_name",
            "entity": "{table_name}",
            "expression": "column or expression",
            "aggregation": "sum|mean|count|avg",
            "description": "what this metric measures"
        }}
    ]
}}

Rules for each field:

data_type mapping:
  int64 → "integer"
  float64 → "decimal"
  object → "string"
  bool → "boolean"
  datetime64 → "date"

semantic_type rules:
  "id" → high cardinality identifier, names with 'id', 'url', 'license'
  "measure" → numeric values to aggregate (price, count, score, revenue, rating)
  "category" → low cardinality strings for grouping (room_type, neighbourhood)
  "time" → date columns (names with 'date', 'since', 'scraped')
  "text" → high cardinality descriptions (description, name, about)
  "url" → URL columns
  "boolean" → true/false columns (is_superhost, instant_bookable)

cardinality rules (based on UNIQUE PERCENTAGE):
  above 75% → "high"
  between 30% and 75% → "medium"
  below 30% → "low"

nullable: true if NULL COUNT > 0

Generate attributes for EVERY column in the table.
Generate 3-5 useful metrics for this table.

Return ONLY valid JSON. No markdown. No explanation.
"""

    response = openai.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[
            {
                "role": "system",
                "content": "Return only valid JSON. No markdown. No explanation."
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


def _generate_relationships(datasets, api_key, sample_rows_per_table=None):
    """
    Generate relationships between tables

    Args:
        datasets: dict of {"name": DataFrame}
        api_key: OpenAI API key
        sample_rows_per_table: dict of {"table_name": [row text strings]} (optional)

    Returns:
        list of relationship dicts
    """
    if len(datasets) < 2:
        return []

    openai.api_key = api_key

    table_info = ""
    for table_name, df in datasets.items():
        table_info += f"  {table_name}: columns = {list(df.columns)}\n"
        if sample_rows_per_table and table_name in sample_rows_per_table:
            rows = sample_rows_per_table[table_name][:3]
            for r in rows:
                table_info += f"    sample: {r[:200]}\n"

    prompt = f"""
I have these tables:
{table_info}

Find relationships between these tables.
Look for shared column names or columns that could be join keys.
For example: if table A has 'id' and table B has 'listing_id', they likely join.

Return a JSON array of relationships:
[
    {{
        "from": "table1",
        "to": "table2",
        "type": "relationship name",
        "cardinality": "1:N or 1:1 or N:N",
        "join_key": "column in from table",
        "target_key": "column in to table",
        "direction": "table1 → table2"
    }}
]

Return ONLY valid JSON array. No markdown.
"""

    response = openai.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[
            {"role": "system", "content": "Return only valid JSON array. No markdown."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.2,
        max_tokens=1000
    )

    raw = response.choices[0].message.content
    if "```json" in raw:
        raw = raw.split("```json")[1]
    if "```" in raw:
        raw = raw.split("```")[0]

    try:
        return json.loads(raw.strip())
    except:
        return []


def generate_semantic_json(datasets, stats_text, api_key, embedded_datasets=None):
    """
    Generate complete semantic JSON for all tables.
    Calls LLM per table to avoid token limits.

    Args:
        datasets: dict of {"name": DataFrame}
        stats_text: formatted stats string
        api_key: OpenAI API key
        embedded_datasets: output of embedding_layer.embed_datasets (optional)

    Returns:
        (entities_json, metrics_json) tuple of strings
    """
    all_entities = []
    all_metrics = []

    # Generate per table
    for table_name, df in datasets.items():
        sample_rows = (
            embedded_datasets[table_name]["texts"][:5]
            if embedded_datasets and table_name in embedded_datasets
            else None
        )
        try:
            result = _generate_entity_json(table_name, df, api_key, sample_rows=sample_rows)
            all_entities.append(result.get("entity", {}))
            all_metrics.extend(result.get("metrics", []))
        except Exception as e:
            all_entities.append({
                "name": table_name,
                "table": table_name,
                "role": "unknown",
                "grain": "unknown",
                "description": f"Failed to generate: {str(e)}",
                "attributes": []
            })

    # Build sample rows per table for relationship detection
    sample_rows_per_table = (
        {t: data["texts"][:3] for t, data in embedded_datasets.items()}
        if embedded_datasets else None
    )

    # Generate relationships
    relationships = _generate_relationships(datasets, api_key, sample_rows_per_table)

    entities_json = json.dumps({
        "entities": all_entities,
        "relationships": relationships
    }, indent=2)

    metrics_json = json.dumps(all_metrics, indent=2)

    return entities_json, metrics_json


def generate_metrics_json(entities_json_str, user_metrics_input, api_key, sample_context=None):
    """
    Generate metrics JSON based on user's natural language metric descriptions.

    Args:
        entities_json_str: JSON string with entities and relationships
        user_metrics_input: numbered natural language list of desired metrics
        api_key: OpenAI API key

    Returns:
        JSON string of metrics array
    """
    openai.api_key = api_key

    sample_section = f"""
---

## SAMPLE DATA (retrieved via embedding similarity per metric)
Use these representative rows to understand real column values, categories, and numeric ranges.

{sample_context}
""" if sample_context else ""

    prompt = f"""
## TASK
You are a data analyst. Convert the user's plain-English metric descriptions into a structured JSON array.
Generate EXACTLY one JSON object per metric the user listed — no more, no less.

---

## SEMANTIC MODEL (available tables and columns)

{entities_json_str}
{sample_section}
---

## USER-REQUESTED METRICS

{user_metrics_input}

---

## OUTPUT FORMAT

Return a JSON array where each element follows this exact structure:

[
    {{
        "name": "snake_case_metric_name",
        "entity": "table_name_from_semantic_model",
        "expression": "exact column name or arithmetic expression (e.g. price, count(*), revenue - cost)",
        "aggregation": "sum | mean | count | avg",
        "description": "one sentence describing what this metric measures"
    }}
]

---

## RULES

1. Map each user metric to a column in the semantic model — use the exact table and column names.
2. Only use columns with semantic_type: "measure", "category", or "time".
   NEVER use columns with semantic_type: "id", "url", or "text".
3. Choose aggregation based on intent:
   - "how many" / "count" / "number of" → count
   - "total" / "sum of" → sum
   - "average" / "mean" / "typical" → mean
   - "percentage" / "rate" → mean or count (use expression accordingly)
4. name must be snake_case and descriptive (e.g. avg_price_per_room_type).
5. entity must exactly match a table name in the semantic model.
6. Generate EXACTLY {len([l for l in user_metrics_input.strip().splitlines() if l.strip()])} metrics — one per user request.

Return ONLY valid JSON array. No markdown. No explanation.
"""

    response = openai.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a precise data modeling assistant. "
                    "You convert natural language metric descriptions into structured JSON. "
                    "Return only valid JSON array. No markdown. No explanation."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.1,
        max_tokens=2048
    )

    raw = response.choices[0].message.content
    if "```json" in raw:
        raw = raw.split("```json")[1]
    if "```" in raw:
        raw = raw.split("```")[0]

    return json.dumps(json.loads(raw.strip()), indent=2)