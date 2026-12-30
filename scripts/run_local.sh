#!/usr/bin/env bash
set -euo pipefail

python -m dai.cli preflight
python -m dai.cli smoke-test

# Review configs/datasets.yaml and the license/access conditions before enabling
# gated or non-commercial sources. prepare rebuilds the selected stage shards.
python -m dai.cli inspect --stage stage1
python -m dai.cli prepare --stage stage1
python -m dai.cli tokenizer --stage stage1
python -m dai.cli train --stage stage1 --max-hours 5.75
python -m dai.cli evaluate --stage stage1
python -m dai.cli export --stage stage1

# After Stage 1 is complete and the reports have been checked:
# python -m dai.cli inspect --stage stage2
# python -m dai.cli prepare --stage stage2
# python -m dai.cli train --stage stage2 --max-hours 5.75
# python -m dai.cli evaluate --stage stage2
# python -m dai.cli export --stage stage2
# python -m dai.cli inspect --stage stage3
# python -m dai.cli prepare --stage stage3
# python -m dai.cli train --stage stage3 --max-hours 5.75
# python -m dai.cli evaluate --stage stage3
# python -m dai.cli export --stage stage3
