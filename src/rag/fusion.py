from collections import defaultdict


def reciprocal_rank_fusion(result_lists, k=60):
    """
    Combine multiple ranked result lists using Reciprocal Rank Fusion (RRF).
    """
    scores = defaultdict(float)

    for results in result_lists:
        for rank, item in enumerate(results):
            key = (item["source"], item["page"])
            scores[key] += 1 / (rank + k)

    # Sort by fused score
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return ranked
