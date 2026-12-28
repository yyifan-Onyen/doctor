"""One device per frozen interviewer. Visibility and receipts fail closed."""
from argparse import ArgumentParser
import os

from revisit import ordinary_memory as memory
from revisit.engine import Engine


def main():
    parser = ArgumentParser()
    parser.add_argument("size", type=int, choices=memory.stats.SIZES)
    b = parser.parse_args().size
    assert (int(os.environ["CUDA_VISIBLE_DEVICES"]), b) in ((4, 4), (5, 8))
    memory.assign()
    bank = memory.grid()
    print("Prompts", {k: len(v) for k, v in bank.items()}, flush=True)
    engine = Engine(b)
    for name in memory.model.READS:
        engine.run(memory.plan.FOLLOW, name, bank[name], alphabet=memory.letters(name))
    memory.done(b)


if __name__ == "__main__":
    main()
