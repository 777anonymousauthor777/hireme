import re


def convert_single_to_double_quotes(text):
    # Replace single-quoted keys or string values with double quotes
    # Handles: {'key': 'value', 'references': ['a', 'b']} ➜ {"key": "value", "references": ["a", "b"]}
    # Pattern for matching single-quoted strings (outside nested structures)
    pattern = r"(?<![a-zA-Z0-9_])'([^']*)'(?![a-zA-Z0-9_])"
    cleaned = re.sub(pattern, r'"\1"', text)

    return cleaned
