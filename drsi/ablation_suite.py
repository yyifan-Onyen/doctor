"""Run the matched ablations and reproduce both score audits with the same workers."""
import argparse
from . import ablation, ablation_reader, ablation_results
from .launch import workers
from .study import OUT, train


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--summarize-only",action="store_true")
    args=cli.parse_args()
    ablation.register()
    ablation_reader.register()
    if not args.summarize_only:
        with workers():
            for method in ablation.ABLATIONS:
                train(method,[ablation.wave(method)],ablation.adapter("r1"))
            for split in ("test","confirm"):
                ablation.assess(split)
                ablation.swap_endings(split)
                ablation_reader.inspect(split)
    ablation_results.summarize()
    print("Audited aggregates:",OUT)


if __name__=="__main__":
    main()
