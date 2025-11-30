"""Few-shot example management and selection"""
import yaml
from functools import lru_cache
from typing import List, Dict
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
from app.utils.constants import (
    FEW_SHOT_EXAMPLES_FILE,
    FEW_SHOT_EXAMPLES_FILE_VIZ,
    FEW_SHOT_EXAMPLE_LIMIT,
    FEW_SHOT_SIMILARITY_THRESHOLD,
)

# Cache sentence transformer model
_sentence_transformer = None


@lru_cache(maxsize=None)
def load_yaml_examples(yaml_file: str) -> Dict:
    """Load examples from YAML file"""
    with open(yaml_file, "r") as file:
        return yaml.safe_load(file)


def get_sentence_transformer():
    """Get or load sentence transformer model"""
    global _sentence_transformer
    if _sentence_transformer is None:
        _sentence_transformer = SentenceTransformer('all-MiniLM-L6-v2')
    return _sentence_transformer


def tfidf_similarity(examples: Dict, query: str):
    """Calculate TF-IDF similarity between query and examples"""
    all_examples = [f"{ex['question']}\n{ex['answer']}" for ex in examples.values()]
    all_texts = [query] + all_examples
    vectorizer = TfidfVectorizer().fit_transform(all_texts)
    cosine_similarities = cosine_similarity(vectorizer[0:1], vectorizer[1:]).flatten()
    return cosine_similarities


async def sentence_transformer_similarity(examples: Dict, query: str):
    """Calculate sentence transformer similarity (async version)"""
    import asyncio
    model = await asyncio.to_thread(get_sentence_transformer)
    example_queries = [f"{ex['question']}" for ex in examples.values()]
    # Run encoding in thread pool since it's CPU-bound
    examples_embeddings = await asyncio.to_thread(model.encode, example_queries)
    query_embedding = await asyncio.to_thread(model.encode, query)
    cosine_similarities = cosine_similarity([query_embedding], examples_embeddings).flatten()
    return cosine_similarities


async def select_relevant_examples(
    query: str,
    examples: Dict,
    n: int = FEW_SHOT_EXAMPLE_LIMIT,
    method: str = "tfidf",
    threshold: float = FEW_SHOT_SIMILARITY_THRESHOLD
) -> List[Dict]:
    """Select relevant examples based on similarity"""
    if method == "tfidf":
        cosine_similarities = tfidf_similarity(examples, query)
    elif method == "sentence_transformer":
        cosine_similarities = await sentence_transformer_similarity(examples, query)
    else:
        raise ValueError(f"Unknown method: {method}")

    # Filter examples based on threshold and get top n
    relevant_indices = [
        i for i, score in enumerate(cosine_similarities) if score > threshold
    ]
    relevant_indices.sort(key=lambda i: cosine_similarities[i], reverse=True)
    top_indices = relevant_indices[:n]

    return [list(examples.values())[i] for i in top_indices]


def generate_dynamic_few_shot_sync(
    query: str,
    method: str = "tfidf",
    allow_viz: bool = False,
    n: int = FEW_SHOT_EXAMPLE_LIMIT,
    threshold: float = FEW_SHOT_SIMILARITY_THRESHOLD
) -> str:
    """Generate few-shot examples string for prompt (synchronous version)"""
    if allow_viz:
        # Load both types of examples
        examples_viz = load_yaml_examples(str(FEW_SHOT_EXAMPLES_FILE_VIZ))
        examples_non_viz = load_yaml_examples(str(FEW_SHOT_EXAMPLES_FILE))
        
        # Create combined dictionary
        combined_examples = {}
        combined_examples.update(examples_non_viz)
        
        # Add visualization examples, overwriting duplicates
        for key, viz_example in examples_viz.items():
            for existing_key in list(combined_examples.keys()):
                if combined_examples[existing_key]['question'] == viz_example['question']:
                    del combined_examples[existing_key]
            combined_examples[key] = viz_example
    else:
        combined_examples = load_yaml_examples(str(FEW_SHOT_EXAMPLES_FILE))

    # Select relevant examples (sync version - only tfidf supported)
    if method == "sentence_transformer":
        # Fallback to tfidf for sync version
        method = "tfidf"
    relevant_examples = select_relevant_examples_sync(query, combined_examples, n, method, threshold)
    
    # Construct the examples string
    examples = ["<examples>"]
    for ex in relevant_examples:
        example = "<example>\n"
        example += f"<task>\n{ex['question']}\n</task>\n"
        example += f"<solution>\n\n{ex['answer']}\n\n</solution>\n"
        example += "</example>"
        examples.append(example)
    examples.append("</examples>")
    
    return "\n".join(examples)


def select_relevant_examples_sync(
    query: str,
    examples: Dict,
    n: int = FEW_SHOT_EXAMPLE_LIMIT,
    method: str = "tfidf",
    threshold: float = FEW_SHOT_SIMILARITY_THRESHOLD
) -> List[Dict]:
    """Select relevant examples based on similarity (synchronous version)"""
    if method == "tfidf":
        cosine_similarities = tfidf_similarity(examples, query)
    else:
        raise ValueError(f"Method {method} not supported in sync mode. Use async version for sentence_transformer.")
    
    # Filter examples based on threshold and get top n
    relevant_indices = [
        i for i, score in enumerate(cosine_similarities) if score > threshold
    ]
    relevant_indices.sort(key=lambda i: cosine_similarities[i], reverse=True)
    top_indices = relevant_indices[:n]

    return [list(examples.values())[i] for i in top_indices]


async def generate_dynamic_few_shot(
    query: str,
    method: str = "tfidf",
    allow_viz: bool = False,
    n: int = FEW_SHOT_EXAMPLE_LIMIT,
    threshold: float = FEW_SHOT_SIMILARITY_THRESHOLD
) -> str:
    """Generate few-shot examples string for prompt (async version)"""
    if allow_viz:
        # Load both types of examples
        examples_viz = load_yaml_examples(str(FEW_SHOT_EXAMPLES_FILE_VIZ))
        examples_non_viz = load_yaml_examples(str(FEW_SHOT_EXAMPLES_FILE))
        
        # Create combined dictionary
        combined_examples = {}
        combined_examples.update(examples_non_viz)
        
        # Add visualization examples, overwriting duplicates
        for key, viz_example in examples_viz.items():
            for existing_key in list(combined_examples.keys()):
                if combined_examples[existing_key]['question'] == viz_example['question']:
                    del combined_examples[existing_key]
            combined_examples[key] = viz_example
    else:
        combined_examples = load_yaml_examples(str(FEW_SHOT_EXAMPLES_FILE))

    # Select relevant examples (now async)
    relevant_examples = await select_relevant_examples(query, combined_examples, n, method, threshold)
    
    # Construct the examples string
    examples = ["<examples>"]
    for ex in relevant_examples:
        example = "<example>\n"
        example += f"<task>\n{ex['question']}\n</task>\n"
        example += f"<solution>\n\n{ex['answer']}\n\n</solution>\n"
        example += "</example>"
        examples.append(example)
    examples.append("</examples>")
    
    return "\n".join(examples)

