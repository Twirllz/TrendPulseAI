import pandas as pd

from src.topic_clustering import assign_topics


def test_text_topic_clustering_creates_ids():
    df = pd.DataFrame(
        {
            "topic_text": [
                "ai agent workflow automation", "autonomous ai agents tools", "agent automation ai",
                "indie game launch players", "game speedrun community", "new indie game trailer",
            ]
        }
    )
    out = assign_topics(df, n_clusters=2)
    assert out["topic_id"].nunique() == 2
    assert out["topic_label"].notna().all()
