
from pathlib import Path

from pyspark.sql import functions as F
from pyspark.ml.functions import (
    vector_to_array,
    array_to_vector
)

from pyspark.ml.feature import VectorAssembler

from pyspark.ml.classification import (
    LogisticRegressionModel,
    DecisionTreeClassificationModel,
    RandomForestClassificationModel,
    GBTClassificationModel,
    LinearSVCModel
)


FEATURE_COLUMNS = [
    "latitude",
    "longitude",
    "depth_m",
    "ctd_temperature",
    "ctd_salinity",
    "ctd_oxygen",
    "year",
    "month",
    "day_of_year"
]

CLASS_NAMES = {
    0: "Not Suitable",
    1: "Moderate",
    2: "Suitable"
}

BASE_MODEL_KEYS = ["lr", "dt", "rf", "gbt", "svm"]

HYBRID_MODELS = {
    "hybrid_1": {
        "name": "LR + RF",
        "components": ["lr", "rf"]
    },
    "hybrid_2": {
        "name": "RF + GBT",
        "components": ["rf", "gbt"]
    },
    "hybrid_3": {
        "name": "DT + RF",
        "components": ["dt", "rf"]
    },
    "hybrid_4": {
        "name": "LR + GBT",
        "components": ["lr", "gbt"]
    },
    "hybrid_5": {
        "name": "SVM + RF",
        "components": ["svm", "rf"]
    },
    "hybrid_6": {
        "name": "LR + RF + GBT",
        "components": ["lr", "rf", "gbt"]
    }
}

DEFAULT_HYBRID = "hybrid_3"

CALIBRATION_EPSILON = 1e-12


# ============================================================
# 1. LOAD SAVED SPARK MODELS
# ============================================================

def load_models(project_root="."):

    root = Path(project_root).resolve()
    base = root / "models/base_models"

    assets = {}

    assets["assembler"] = VectorAssembler.load(
        str(base / "vector_assembler")
    )

    assert (
        assets["assembler"].getInputCols()
        == FEATURE_COLUMNS
    )

    assets["native_models"] = {
        "lr": LogisticRegressionModel.load(
            str(base / "logistic_regression")
        ),
        "dt": DecisionTreeClassificationModel.load(
            str(base / "decision_tree")
        ),
        "rf": RandomForestClassificationModel.load(
            str(base / "random_forest")
        )
    }

    assets["gbt_models"] = {
        i: GBTClassificationModel.load(
            str(base / "gbt_ovr" / f"class_{i}")
        )
        for i in range(3)
    }

    assets["svm_models"] = {
        i: LinearSVCModel.load(
            str(
                base / "svm_ovr" / f"class_{i}"
                / "svm_model"
            )
        )
        for i in range(3)
    }

    assets["svm_calibrators"] = {
        i: LogisticRegressionModel.load(
            str(
                base / "svm_ovr" / f"class_{i}"
                / "probability_calibrator"
            )
        )
        for i in range(3)
    }

    assets["probability_calibrators"] = {
        key: LogisticRegressionModel.load(
            str(
                root / "models/probability_calibrators"
                / key
            )
        )
        for key in ["lr", "dt", "rf", "gbt"]
    }

    return assets


# ============================================================
# 2. PROBABILITY NORMALIZATION
# ============================================================

def normalize_probabilities(values):

    total = F.aggregate(
        values,
        F.lit(0.0),
        lambda acc, value: acc + value
    )

    return F.when(
        total > 0,
        F.transform(
            values,
            lambda value: value / total
        )
    )


# ============================================================
# 3. EXTRACT MODEL PROBABILITIES
# ============================================================

def extract_probability(df, model, output_col):

    probability_col = model.getProbabilityCol()

    return (
        model.transform(df)
        .withColumn(
            output_col,
            vector_to_array(F.col(probability_col))
        )
        .drop(
            probability_col,
            model.getPredictionCol(),
            model.getRawPredictionCol()
        )
    )


# ============================================================
# 4. NATIVE MULTICLASS MODELS
# ============================================================

def native_probabilities(df, model_key, assets):

    model = assets["native_models"][model_key]

    return extract_probability(
        df,
        model,
        "base_probability"
    )


# ============================================================
# 5. GBT ONE-VS-REST PROBABILITIES
# ============================================================

def gbt_probabilities(df, assets):

    result = df

    temporary_columns = []

    for class_id in range(3):

        model = assets["gbt_models"][class_id]

        probability_col = f"_gbt_array_{class_id}"
        positive_col = f"_gbt_positive_{class_id}"

        result = extract_probability(
            result,
            model,
            probability_col
        )

        result = (
            result
            .withColumn(
                positive_col,
                F.col(probability_col)[1]
            )
            .drop(probability_col)
        )

        temporary_columns.append(positive_col)

    return (
        result
        .withColumn(
            "base_probability",
            normalize_probabilities(
                F.array(*[
                    F.col(column)
                    for column in temporary_columns
                ])
            )
        )
        .drop(*temporary_columns)
    )


# ============================================================
# 6. SVM CALIBRATED ONE-VS-REST PROBABILITIES
# ============================================================

def svm_probabilities(df, assets):

    result = df

    temporary_columns = []

    for class_id in range(3):

        svm = assets["svm_models"][class_id]

        calibrator = assets["svm_calibrators"][class_id]

        raw_col = svm.getRawPredictionCol()

        calibration_features = (
            calibrator.getFeaturesCol()
        )

        probability_col = f"_svm_array_{class_id}"
        positive_col = f"_svm_positive_{class_id}"

        result = (
            svm.transform(result)
            .withColumn(
                calibration_features,
                array_to_vector(
                    F.array(
                        vector_to_array(
                            F.col(raw_col)
                        )[1]
                    )
                )
            )
            .drop(
                raw_col,
                svm.getPredictionCol()
            )
        )

        result = extract_probability(
            result,
            calibrator,
            probability_col
        )

        result = (
            result
            .withColumn(
                positive_col,
                F.col(probability_col)[1]
            )
            .drop(
                probability_col,
                calibration_features
            )
        )

        temporary_columns.append(positive_col)

    return (
        result
        .withColumn(
            "svm_probability",
            normalize_probabilities(
                F.array(*[
                    F.col(column)
                    for column in temporary_columns
                ])
            )
        )
        .drop(*temporary_columns)
    )


# ============================================================
# 7. CALIBRATE BASE MODEL PROBABILITIES
# ============================================================

def predict_base_probabilities(
    df,
    model_key,
    assets
):

    if model_key == "svm":

        return svm_probabilities(df, assets)

    if model_key == "gbt":

        result = gbt_probabilities(df, assets)

    elif model_key in ["lr", "dt", "rf"]:

        result = native_probabilities(
            df,
            model_key,
            assets
        )

    else:

        raise ValueError(
            f"Unknown model: {model_key}"
        )

    calibrator = (
        assets["probability_calibrators"][model_key]
    )

    calibration_features = (
        calibrator.getFeaturesCol()
    )

    result = result.withColumn(
        calibration_features,
        array_to_vector(
            F.transform(
                F.col("base_probability"),
                lambda value: F.log(
                    F.greatest(
                        F.lit(CALIBRATION_EPSILON),
                        F.least(F.lit(1.0), value)
                    )
                )
            )
        )
    )

    result = extract_probability(
        result,
        calibrator,
        f"{model_key}_probability"
    )

    return result.drop(
        "base_probability",
        calibration_features
    )


# ============================================================
# 8. HYBRID SOFT-VOTING PREDICTIONS
# ============================================================

def predict_hybrids(
    df,
    assets,
    hybrid_keys=None
):

    if hybrid_keys is None:

        hybrid_keys = list(HYBRID_MODELS)

    for key in hybrid_keys:

        if key not in HYBRID_MODELS:

            raise ValueError(
                f"Unknown hybrid: {key}"
            )

    result = assets["assembler"].transform(df)

    required_models = {
        component
        for key in hybrid_keys
        for component in HYBRID_MODELS[key]["components"]
    }

    # Each required base model is evaluated only once.

    for model_key in BASE_MODEL_KEYS:

        if model_key in required_models:

            result = predict_base_probabilities(
                result,
                model_key,
                assets
            )

    for hybrid_key in hybrid_keys:

        components = (
            HYBRID_MODELS[hybrid_key]["components"]
        )

        probability_col = (
            f"{hybrid_key}_probability"
        )

        prediction_col = (
            f"{hybrid_key}_prediction"
        )

        probabilities = F.array(*[
            sum(
                F.col(
                    f"{model_key}_probability"
                )[class_id]
                for model_key in components
            ) / float(len(components))

            for class_id in range(3)
        ])

        result = (
            result
            .withColumn(
                probability_col,
                probabilities
            )
            .withColumn(
                prediction_col,
                F.expr(
                    f"CAST(array_position("
                    f"{probability_col}, "
                    f"array_max({probability_col})"
                    f") - 1 AS INT)"
                )
            )
        )

    return result
