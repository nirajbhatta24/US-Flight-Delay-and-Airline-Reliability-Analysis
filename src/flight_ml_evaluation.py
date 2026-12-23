
from pyspark.sql import functions as F
from pyspark.ml.evaluation import BinaryClassificationEvaluator


def safe_divide(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def evaluate_binary_predictions(predictions):

    confusion = predictions.agg(
        F.count(F.when(
            (F.col("label") == 0.0) &
            (F.col("prediction") == 0.0), 1
        )).alias("tn"),

        F.count(F.when(
            (F.col("label") == 0.0) &
            (F.col("prediction") == 1.0), 1
        )).alias("fp"),

        F.count(F.when(
            (F.col("label") == 1.0) &
            (F.col("prediction") == 0.0), 1
        )).alias("fn"),

        F.count(F.when(
            (F.col("label") == 1.0) &
            (F.col("prediction") == 1.0), 1
        )).alias("tp")
    ).first()

    tn = confusion["tn"]
    fp = confusion["fp"]
    fn = confusion["fn"]
    tp = confusion["tp"]

    total = tn + fp + fn + tp

    accuracy = safe_divide(tp + tn, total)
    precision = safe_divide(tp, tp + fp)
    recall = safe_divide(tp, tp + fn)
    specificity = safe_divide(tn, tn + fp)

    f1 = safe_divide(
        2 * precision * recall,
        precision + recall
    )

    balanced_accuracy = (
        recall + specificity
    ) / 2.0

    roc_evaluator = BinaryClassificationEvaluator(
        labelCol="label",
        rawPredictionCol="score",
        metricName="areaUnderROC",
        numBins=0
    )

    pr_evaluator = BinaryClassificationEvaluator(
        labelCol="label",
        rawPredictionCol="score",
        metricName="areaUnderPR",
        numBins=0
    )

    return {
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1_score": f1,
        "balanced_accuracy": balanced_accuracy,
        "roc_auc": roc_evaluator.evaluate(predictions),
        "pr_auc": pr_evaluator.evaluate(predictions)
    }
