import torch

# creating dataset
vocab = "0123456789+-/*=."
special_tokens = [
    "<|start_of_expr|>",
    "<|end_of_expr|>",
    "<|pad|>",
]

tokenizer = {t: i for i, t in enumerate(special_tokens)}
for i, c in enumerate(vocab):
    tokenizer[c] = i + len(special_tokens)

inv_tokenizer = {i: t for t, i in tokenizer.items()}


def create_expr_add(a: int, b: int):
    c = a + b
    a_str = str(a)[::-1]
    b_str = str(b)[::-1]
    c_str = str(c)[::-1]

    return a_str + "+" + b_str + "=" + c_str


def create_expr_mult(a: int, b: int):
    c = a * b
    a_str = str(a)[::-1]
    b_str = str(b)[::-1]
    c_str = str(c)[::-1]

    return a_str + "*" + b_str + "=" + c_str


def create_expr_sub(a: int, b: int):
    c = a - b
    a_str = str(a)[::-1]
    b_str = str(b)[::-1]
    c_str = str(c)[::-1]

    return a_str + "-" + b_str + "=" + c_str


samples = []
for i in range(10):
    for j in range(10):
        samples.extend(
            [
                create_expr_add(i, j),
                create_expr_mult(i, j),
                create_expr_sub(i, j),
            ]
        )


# tokenize
tokens = []
max_len = 0
for sample in samples:
    sample_tokens = [tokenizer["<|start_of_expr|>"]]
    for c in sample:
        sample_tokens.append(tokenizer[c])
    sample_tokens.append(tokenizer["<|end_of_expr|>"])
    max_len = max(max_len, len(sample_tokens))
    tokens.append(sample_tokens)

# pad seq to max len
for sample_tokens in tokens:
    sample_tokens.extend([tokenizer["<|pad|>"]] * (max_len - len(sample_tokens)))

tokens_tensor = torch.tensor(tokens)  # (b, t)
input_tokens = tokens_tensor[:, :-1].contiguous()
target_tokens = tokens_tensor[:, 1:].contiguous()
