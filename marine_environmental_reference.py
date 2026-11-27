
import json
import math

from pathlib import Path


# ============================================================
# 1. LOAD ENVIRONMENTAL REFERENCE
# ============================================================

def load_reference(project_root="."):

    path = (
        Path(project_root)
        / "models/environmental_reference.json"
    )

    with path.open("r") as file:
        reference = json.load(file)

    for zone in reference["depth_zones"]:

        baseline = reference["baselines"][zone["name"]]

        for variable in ["temperature", "salinity", "oxygen"]:

            mean = baseline[variable]["mean"]
            std = baseline[variable]["std"]

            if not (
                math.isfinite(mean)
                and math.isfinite(std)
                and std > 0
            ):
                raise ValueError(
                    f"Invalid baseline: {zone['name']} - {variable}"
                )

    return reference


# ============================================================
# 2. VALIDATE NUMERIC INPUTS
# ============================================================

def finite_number(value):

    try:

        number = float(value)

        return number if math.isfinite(number) else None

    except (TypeError, ValueError, OverflowError):

        return None


# ============================================================
# 3. IDENTIFY DEPTH ZONE
# ============================================================

def get_depth_zone(depth_m, reference):

    depth = finite_number(depth_m)

    if depth is None or depth < 0:
        return None

    for zone in reference["depth_zones"]:

        maximum = zone["maximum_depth_m"]

        if maximum is None or depth <= maximum:
            return zone["name"]

    return None


# ============================================================
# 4. CLASSIFY ENVIRONMENTAL SUITABILITY
# ============================================================

def classify_anomaly(maximum_anomaly, reference):

    if maximum_anomaly is None:
        return None, "Unknown"

    if maximum_anomaly >= reference["not_suitable_threshold"]:

        class_id = 0

    elif maximum_anomaly >= reference["moderate_threshold"]:

        class_id = 1

    else:

        class_id = 2

    return class_id, reference["class_names"][str(class_id)]


# ============================================================
# 5. CALCULATE ENVIRONMENTAL ASSESSMENT
# ============================================================

def assess_environment(
    depth_m,
    temperature,
    salinity,
    oxygen,
    reference
):

    depth_zone = get_depth_zone(
        depth_m,
        reference
    )

    measurements = {
        "temperature": finite_number(temperature),
        "salinity": finite_number(salinity),
        "oxygen": finite_number(oxygen)
    }

    anomalies = {
        key: None for key in measurements
    }

    warnings = []

    # Match the physical ranges used during data cleaning.

    validators = {
        "temperature": lambda x: -5 <= x <= 40,
        "salinity": lambda x: 0 < x <= 50,
        "oxygen": lambda x: 0 <= x <= 600
    }

    for variable, value in measurements.items():

        if value is None:

            warnings.append(
                f"{variable.capitalize()} measurement unavailable."
            )

        elif not validators[variable](value):

            warnings.append(
                f"{variable.capitalize()} outside accepted data range."
            )

            measurements[variable] = None

    if depth_zone is None:

        warnings.append("Missing or invalid depth.")

    else:

        baseline = reference["baselines"][depth_zone]

        for variable, value in measurements.items():

            if value is not None:

                anomalies[variable] = (
                    value - baseline[variable]["mean"]
                ) / baseline[variable]["std"]

    # Environmental anomaly score:
    # Mean absolute anomaly across available measurements.

    available_anomalies = [
        abs(value)
        for value in anomalies.values()
        if value is not None
    ]

    component_count = len(available_anomalies)

    anomaly_score = (
        sum(available_anomalies) / component_count
        if component_count > 0
        else None
    )

    # Suitability requires all three environmental variables.

    maximum_anomaly = (
        max(available_anomalies)
        if component_count == 3
        else None
    )

    class_id, suitability_label = classify_anomaly(
        maximum_anomaly,
        reference
    )

    # ========================================================
    # 6. ENVIRONMENTAL STRESS INDICATORS
    # ========================================================

    temperature_stress = (
        min(abs(anomalies["temperature"]) / 3, 1.0)
        if anomalies["temperature"] is not None
        else None
    )

    salinity_stress = (
        min(abs(anomalies["salinity"]) / 3, 1.0)
        if anomalies["salinity"] is not None
        else None
    )

    # Oxygen stress represents oxygen depletion
    # relative to the historical reference.

    oxygen_stress = (
        min(max(-anomalies["oxygen"] / 3, 0.0), 1.0)
        if anomalies["oxygen"] is not None
        else None
    )

    anomaly_stress = (
        min(anomaly_score / 3, 1.0)
        if anomaly_score is not None
        else None
    )

    stress_indicators = {
        "temperature_stress": temperature_stress,
        "salinity_stress": salinity_stress,
        "oxygen_stress": oxygen_stress,
        "anomaly_stress": anomaly_stress
    }

    # ========================================================
    # 7. ENVIRONMENTAL HEALTH SCORE
    # ========================================================

    environmental_stress_score = None
    environmental_health_score = None

    if component_count == 3:

        environmental_stress_score = (
            sum(stress_indicators.values()) / 4
        )

        environmental_health_score = max(
            0.0,
            min(
                100.0,
                (1 - environmental_stress_score) * 100
            )
        )

    else:

        warnings.append(
            "Complete environmental measurements are required "
            "for suitability and health scoring."
        )

    # ========================================================
    # 8. RETURN ASSESSMENT RESULTS
    # ========================================================

    return {
        "depth_zone": depth_zone,

        "measurements": measurements,

        "anomalies": anomalies,

        "anomaly_component_count": component_count,

        "environmental_anomaly_score": anomaly_score,

        "max_environmental_anomaly": maximum_anomaly,

        "suitability_class": class_id,

        "suitability_label": suitability_label,

        "stress_indicators": stress_indicators,

        "environmental_stress_score":
            environmental_stress_score,

        "environmental_health_score":
            environmental_health_score,

        "reference_type": reference["reference_type"],

        "independent_biological_validation":
            reference["independent_biological_validation"],

        "warnings": warnings
    }
