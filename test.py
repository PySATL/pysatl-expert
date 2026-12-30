import numpy as np

from pysatl_expert.app import recommend_ml

# Генерируем выборку из нормального распределения
rng = np.random.default_rng(42)
sample = rng.normal(loc=0, scale=1, size=100)

result = recommend_ml(
    sample,
    model_path="artifacts/hrf/model/rf_expert_model.joblib",
)

if result.error:
    print("Ошибка:", result.error)
else:
    print("Распределение:", result.prediction["label"])

    print("\nОценки модели:")
    scores = result.prediction["scores"]

    for name, score in sorted(
        scores.items(), key=lambda x: x[1], reverse=True
    ):
        print(f"{name}: {score:.4f}")

    print("\nПараметры:", result.analysis.parameters)
    print("\nКритерии:", result.analysis.statistics)