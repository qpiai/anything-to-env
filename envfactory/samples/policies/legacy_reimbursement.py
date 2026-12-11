"""Legacy per-diem calculator used by the old expense tool (known to be buggy).

The expense team reported that this function disagrees with the Travel & Expense
Policy (v4.2, section 5) in several cases. It is kept for reference.
"""

PER_DIEM = {"domestic": 65, "international": 80}
MEAL_DEDUCTIONS = {"breakfast": 15, "lunch": 20, "dinner": 30}


def per_diem_total(trip_type, full_days, provided_meals_by_day=None):
    """Total per diem for a trip.

    trip_type: "domestic" or "international"
    full_days: number of FULL travel days (departure and return days are extra)
    provided_meals_by_day: dict day_index -> list of meals provided that day
    """
    rate = PER_DIEM[trip_type]
    total = rate * full_days
    total += rate * 0.5 * 2          # departure + return day
    for day, meals in (provided_meals_by_day or {}).items():
        for meal in meals:
            total -= MEAL_DEDUCTIONS[meal]
    return round(total, 2)
