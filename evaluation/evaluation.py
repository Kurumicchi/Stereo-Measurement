def calculate_percentage_error(actual, measured):
    """Both inputs must use the same unit"""
    if actual <= 0:
        raise ValueError("Actual measurement must be greater than zero.")
    if measured < 0:
        raise ValueError("Measured value cannot be negative.")

    return abs(actual - measured) / actual * 100.0


def evaluate_measurements(actual, measured):
    """
    Compare dictionaries with matching measurement names
    Example: {"person_height": 170.0, "object_length": 15.0}
    """
    results = {}

    for name, actual_value in actual.items():
        if name not in measured:
            print(f"[SKIP] No program measurement for: {name}")
            continue

        program_value = measured[name]
        error = calculate_percentage_error(actual_value, program_value)

        results[name] = {
            "actual_cm": float(actual_value),
            "measured_cm": float(program_value),
            "error_percent": float(error)
        }

        print(f"\\n{name}")
        print(f"  Actual:   {actual_value:.2f} cm")
        print(f"  Program:  {program_value:.2f} cm")
        print(f"  Error:    {error:.2f}%")

    return results


if __name__ == "__main__":
    # Placeholder
    actual_example = {
        "person_height": 170.0,
        "object_length": 15.0
    }
    measured_example = {
        "person_height": 168.0,
        "object_length": 14.5
    }

    print("EXAMPLE ONLY - NOT EXPERIMENTAL RESULTS")
    evaluate_measurements(actual_example, measured_example)
