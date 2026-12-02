import pathlib


def read_instruction(filename: str) -> str:
    """Read one instruction file from patterns/instructions."""
    instruction_path = pathlib.Path(__file__).parent / "instructions" / filename
    return instruction_path.read_text(encoding="utf-8")
