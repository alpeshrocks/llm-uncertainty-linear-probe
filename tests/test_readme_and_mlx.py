import os

import pytest

from idkprobe.cli import MODELS
from idkprobe.report import END, README, START, load_analysis, readme_block


def test_readme_block_matches_the_results_files() -> None:
    text = README.read_text("utf-8")
    block = START + text.split(START, 1)[1].split(END, 1)[0] + END
    assert block == readme_block({model: load_analysis(model) for model in MODELS})


def test_no_home_paths_in_the_repository() -> None:
    root = README.parent
    for path in [*root.glob("src/**/*.py"), *root.glob("*.md"), *root.glob("results/*.md")]:
        assert "/Users/" not in path.read_text("utf-8"), path


@pytest.mark.mlx
@pytest.mark.skipif(os.environ.get("IDKPROBE_MLX") != "1", reason="set IDKPROBE_MLX=1 to load")
def test_real_reader_answers_one_question() -> None:
    from idkprobe.mlx_reader import MLXReader, known_path

    if not (known_path(MODELS[0]) / "config.json").exists():
        pytest.skip("local model weights are not on this machine")
    reading = MLXReader.load(MODELS[0]).read("What is 2 + 3?")
    assert reading.states.shape[0] == 25 and "5" in reading.reply
