import torch

from dataset import (
    input_tokens,
    inv_tokenizer,
    special_tokens,
    target_tokens,
    tokenizer,
    tokens_tensor,
)
from swol_calculator import Config, SwolCalculator


@torch.no_grad()
def generate(model: torch.nn.Module, eos_idx: int, tokens: list, max_token: int = 100):
    model.eval()
    idx = tokens[-1]
    while idx != eos_idx and len(tokens) < max_token:
        tokens_tensor = torch.tensor(tokens)[None, ...]
        logits, _ = model(tokens_tensor)
        probs = logits.softmax(dim=-1)
        idx = torch.argmax(probs, dim=-1)[0][-1].item()
        tokens.append(idx)


def main():
    torch.manual_seed(10)

    print(f"Token count: {tokens_tensor.numel()}")
    config = Config(
        dim=8, num_heads=4, num_blocks=4, ffn_mult=2, padding_idx=tokenizer["<|pad|>"]
    )
    model = SwolCalculator(config)

    state = model.state_dict()
    torch.compile(model)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)

    loss_log = []
    for step in range(100):
        optimizer.zero_grad()
        logits, loss = model(input_tokens, target_tokens)
        loss.backward()
        optimizer.step()
        print(f"step: {step+1}, loss: {loss.item():.5f}")
        loss_log.append(loss.item())

    # import matplotlib.pyplot as plt

    # plt.plot(loss_log)
    # plt.xlabel("steps")
    # plt.ylabel("loss")
    # plt.yscale("log")
    # plt.show()

    eqs = [
        "1+1=",
        "9+2=",
        "8+8=",
        "4+4+1=",
        "9*9=",
        "7-2=",
        "3-5=",
    ]
    print("-" * 70, "\nSwol Calculator predictions:")
    for eq in eqs:
        tokens = [tokenizer["<|start_of_expr|>"]]
        for c in eq:
            tokens.append(tokenizer[c])

        generate(model, tokenizer["<|end_of_expr|>"], tokens)
        pred_eq = "".join([inv_tokenizer[tok] for tok in tokens])
        # deocode by flipping the numbers in the string without flipping the operators and the equal sign
        for sp_tok in special_tokens:
            pred_eq = pred_eq.replace(sp_tok, "")
        question, ans = pred_eq.split("=")
        ans = ans[::-1]
        pred_eq = question + "=" + ans
        print(pred_eq)


if __name__ == "__main__":
    main()
