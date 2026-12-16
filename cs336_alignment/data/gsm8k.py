import json


def load_gsm8k(path):
    examples = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            examples.append(
                {
                    "question": row["question"],
                    "ground_truth": row["answer"].rsplit("####", 1)[-1].strip(),
                }
            )
    return examples
