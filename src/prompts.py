CONDITIONS = ('json_ra', 'json_ar')

INSTRUCTION = (
    'You are a math expert. Solve step-by-step in JSON format.\n'
    'The "answer" field must contain only the final numerical answer '
    'as a JSON number, without units or equations.\n'
)

INSTRUCTIONS = {
    'json_ra': INSTRUCTION + '{ "reasoning": "solution", "answer": 0 }',
    'json_ar': INSTRUCTION + '{ "answer": 0, "reasoning": "solution" }'
}


def make_messages(question, condition):

    return [
        {
            'role': 'system',
            'content': INSTRUCTIONS[condition]
        },
        {
            'role': 'user',
            'content': f'Problem: {question}'
        }
    ]