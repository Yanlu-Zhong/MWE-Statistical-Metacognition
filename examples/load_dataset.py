from mwe_metacognition_ml.io import load_features, load_ml_matrix

features = load_features()
ml = load_ml_matrix()
print(features.head())
print(ml[["speaker_group", "rating_type", "rating", "corpus_z"]].head())
