import openai
import numpy as np
import pandas as pd


def embed_datasets(datasets, api_key, sample_size=100):
    """
    Sample rows from each dataset, convert to text, and embed.

    Args:
        datasets: dict of {"table_name": DataFrame}
        api_key: OpenAI API key
        sample_size: number of rows to embed per dataset (default 100)

    Returns:
        dict of {"table_name": {"texts": [...], "embeddings": np.ndarray}}
    """
    openai.api_key = api_key
    embedded = {}

    for table_name, df in datasets.items():
        sample = df.sample(min(sample_size, len(df)), random_state=42)

        texts = []
        for _, row in sample.iterrows():
            parts = [f"{col}: {val}" for col, val in row.items() if pd.notna(val)]
            texts.append(f"[{table_name}] " + " | ".join(parts))

        response = openai.embeddings.create(
            model="text-embedding-ada-002",
            input=texts
        )

        vectors = np.array([item.embedding for item in response.data])

        embedded[table_name] = {
            "texts": texts,
            "embeddings": vectors
        }

    return embedded


def retrieve_relevant_rows(embedded_datasets, metric, api_key, top_k=5):
    """
    Embed a metric description and retrieve top-K most similar rows
    from the metric's entity table using cosine similarity.

    Args:
        embedded_datasets: output of embed_datasets
        metric: metric dict with "name", "description", "entity"
        api_key: OpenAI API key
        top_k: number of rows to retrieve

    Returns:
        list of relevant row text strings
    """
    openai.api_key = api_key

    query = f"{metric.get('name', '')} — {metric.get('description', '')}"

    response = openai.embeddings.create(
        model="text-embedding-ada-002",
        input=[query]
    )
    query_vector = np.array(response.data[0].embedding)

    table_name = metric.get("entity", "")
    tables_to_search = (
        {table_name: embedded_datasets[table_name]}
        if table_name in embedded_datasets
        else embedded_datasets
    )

    results = []
    for data in tables_to_search.values():
        embeddings = data["embeddings"]
        texts = data["texts"]

        norms = np.linalg.norm(embeddings, axis=1) * np.linalg.norm(query_vector)
        similarities = embeddings.dot(query_vector) / np.where(norms == 0, 1e-10, norms)

        top_indices = np.argsort(similarities)[::-1][:top_k]
        results.extend([texts[i] for i in top_indices])

    return results


def build_context_for_queries(embedded_datasets, query_lines, api_key, top_k=5):
    """
    Embed plain-text query lines (e.g. user's natural language metric requests)
    and retrieve relevant sample rows for each. Used in semantic layer metric generation.

    Args:
        embedded_datasets: output of embed_datasets
        query_lines: list of plain-text strings (one per user metric request)
        api_key: OpenAI API key
        top_k: number of rows to retrieve per query

    Returns:
        formatted string to inject into the LLM prompt
    """
    openai.api_key = api_key

    response = openai.embeddings.create(
        model="text-embedding-ada-002",
        input=query_lines
    )
    query_vectors = [np.array(item.embedding) for item in response.data]

    context_parts = []
    for query_text, query_vector in zip(query_lines, query_vectors):
        context_parts.append(f"Requested metric: {query_text}")
        context_parts.append("Representative sample rows:")

        for data in embedded_datasets.values():
            embeddings = data["embeddings"]
            texts = data["texts"]

            norms = np.linalg.norm(embeddings, axis=1) * np.linalg.norm(query_vector)
            similarities = embeddings.dot(query_vector) / np.where(norms == 0, 1e-10, norms)
            top_indices = np.argsort(similarities)[::-1][:top_k]
            context_parts.extend([f"  {texts[i][:200]}" for i in top_indices])

        context_parts.append("")

    return "\n".join(context_parts)


def build_sample_context(embedded_datasets, metrics, api_key, top_k=5):
    """
    Build a formatted sample context string for all metrics to inject into the LLM prompt.

    Args:
        embedded_datasets: output of embed_datasets
        metrics: list of metric dicts
        api_key: OpenAI API key
        top_k: number of rows to retrieve per metric

    Returns:
        formatted string
    """
    context_parts = []

    for metric in metrics:
        rows = retrieve_relevant_rows(embedded_datasets, metric, api_key, top_k=top_k)
        context_parts.append(f"Metric: {metric.get('name')} — {metric.get('description')}")
        context_parts.append("Representative sample rows:")
        context_parts.extend([f"  {r}" for r in rows])
        context_parts.append("")

    return "\n".join(context_parts)
