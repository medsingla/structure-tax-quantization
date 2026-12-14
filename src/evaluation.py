import json
import re
from decimal import Decimal, InvalidOperation


NUMBER = r'[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|[+-]?\.\d+'


def numeric_value(value):

    if isinstance(value, bool):

        return None

    if isinstance(value, (int, float, Decimal)):

        text = str(value)

    elif isinstance(value, str):

        text = re.sub(r'^\$\s*', '', value.strip())
        match = re.fullmatch(
            rf'({NUMBER})(?:\s*(?:%|percent|percentage|dollars?|cents?|'
            r'minutes?|hours?|seconds?|days?|weeks?|months?|years?|'
            r'apples?|eggs?|items?|people|students?|miles?|meters?|'
            r'kilometers?|feet|pounds?|grams?|kilograms?))?',
            text,
            re.I
        )

        if not match:

            return None

        text = match.group(1).replace(',', '')

    else:

        return None

    try:

        number = Decimal(text)
        return number if number.is_finite() else None

    except InvalidOperation:

        return None


def normalize_json(text):

    text = text.strip()
    match = re.fullmatch(
        r'```(?:json)?[ \t]*\r?\n(.*?)\r?\n?```',
        text,
        re.I | re.S
    )

    return match.group(1).strip() if match else text


def recover_answer(text):

    tokens = list(re.finditer(r'"(?:\\.|[^"\\])*"|[^\s]', text, re.S))
    answers = []

    for i, token in enumerate(tokens[:-1]):

        if token.group() != '"answer"' or tokens[i + 1].group() != ':':

            continue

        tail = text[tokens[i + 1].end():].lstrip()
        match = re.match(rf'(?:("(?:\\.|[^"\\])*")|({NUMBER}))(?=\s*[,}}\]\r\n]|\s*$)', tail, re.S)

        if not match:

            return None

        try:

            value = json.loads(match.group(1)) if match.group(1) else match.group(2)

        except ValueError:

            return None

        number = numeric_value(value)

        if number is None:

            return None

        answers.append(number)

    return str(answers[0]) if answers and len(set(answers)) == 1 else None


def evaluate(output, reference, condition):

    if condition not in ('json_ra', 'json_ar'):

        raise ValueError(f'Unknown condition: {condition}')

    expected = ['reasoning', 'answer'] if condition == 'json_ra' else ['answer', 'reasoning']
    raw = normalize_json(output)
    duplicate_keys = False

    def object_pairs(pairs):

        nonlocal duplicate_keys
        obj = {}

        for key, value in pairs:

            if key in obj:

                duplicate_keys = True

            obj[key] = value

        return obj

    def reject_constant(value):

        raise ValueError(f'Invalid JSON constant: {value}')

    try:

        obj = json.loads(raw, object_pairs_hook=object_pairs, parse_constant=reject_constant)

    except (ValueError, TypeError):

        obj = None

    parseable = isinstance(obj, dict)
    has_fields = parseable and all(key in obj for key in expected)

    correct_order = (
        has_fields
        and not duplicate_keys
        and list(obj).index(expected[0]) < list(obj).index(expected[1])
    )

    valid_format = (
        parseable
        and not duplicate_keys
        and list(obj) == expected
        and isinstance(obj['reasoning'], str)
        and type(obj['answer']) in (int, float)
        and numeric_value(obj['answer']) is not None
    )

    if parseable and not duplicate_keys:

        answer = obj.get('answer')
        method = 'json' if answer is not None else 'none'

    else:

        answer = recover_answer(raw)
        method = 'json_field_recovery' if answer is not None else 'none'

    prediction = numeric_value(answer)
    gold = numeric_value(reference)
    correct = prediction is not None and gold is not None and prediction == gold

    return {
        'correct': correct,
        'parseable': parseable,
        'has_required_fields': has_fields,
        'correct_order': correct_order,
        'valid_format': valid_format,
        'order_compliant_correct': correct and correct_order,
        'end_to_end_success': correct and valid_format,
        'extracted_answer': answer,
        'extraction_method': method
    }