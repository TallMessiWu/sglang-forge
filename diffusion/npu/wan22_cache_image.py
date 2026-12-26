"""Prepare one portable I2V input for all serial and parallel CFG requests."""

from pathlib import Path


def _padded_rgb():
    from PIL import Image, ImageOps

    with Image.open(Path(__file__).resolve().parents[1] / "assets/gyro.jpg") as image:
        return ImageOps.pad(image.convert("RGB"), (1280, 720), color="black")


def prepare_input(root: Path) -> None:
    image = _padded_rgb()
    with (root / "input.png").open("xb") as stream:
        image.save(stream, format="PNG")


def verify_input(root: Path) -> None:
    from PIL import Image

    # Reports can move off the NPU host. Use only the PNG shipped with the run.
    with Image.open(root / "input.png") as image:
        expected = _padded_rgb()
        if (
            image.format != "PNG"
            or image.mode != expected.mode
            or image.size != expected.size
            or image.tobytes() != expected.tobytes()
        ):
            raise ValueError(f"{root}/input.png 与固定的 I2V 输入不一致")
