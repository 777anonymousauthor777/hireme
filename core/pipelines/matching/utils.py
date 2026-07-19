import statistics
from collections import Counter
from typing import List, Union


def select_safe_majority(values: List[Union[int, float]]) -> Union[int, float]:
    """
    Return the most common value from a list. In case of ties in the count, return the highest value.
    """
    counter = Counter(values)
    sorted_count = sorted(counter.most_common(), key=lambda x: (x[1], x[0]), reverse=True)
    return sorted_count[0][0]


def select_majority_median(values: List[Union[int, float]]) -> Union[int, float]:
    """
    Return the most common value (mode) from a list.
    In case of a tie where all values are equally common, return the median.
    """
    counter = Counter(values)
    most_common = counter.most_common()

    # Check if there's a clear mode
    if len(most_common) == 1 or most_common[0][1] > most_common[1][1]:
        return most_common[0][0]

    # Tie case: no unique mode (e.g., [1, 2, 3])
    return statistics.median(values)
