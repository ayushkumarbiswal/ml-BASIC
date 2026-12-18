"""Images: pictures as grids of numbers.

read_image, from_values, pixels, grey, shrink, regions, colours, edges,
apply_kernel, KERNELS, pool, shift, print_image, to_record.

The library reads PGM and PPM files, which store pixels as plain numbers.
Compressed formats such as PNG and JPEG need decoding modules beyond what
stages 1 to 4 allow; convert them with any package you like (Pillow, for
example) and pass the pixels in as lists of numbers with from_values.

Stage 2: no imports.
"""

from .records import Record


class Image:
    """A picture: rows of pixels. A grey pixel is a number; a colour pixel is (red, green, blue)."""

    def __init__(self, rows, top=255):
        self.rows = [list(row) for row in rows]
        self.top = top

    @property
    def width(self):
        return len(self.rows[0]) if self.rows else 0

    @property
    def height(self):
        return len(self.rows)

    @property
    def colour(self):
        return bool(self.rows) and isinstance(self.rows[0][0], (tuple, list))

    def __repr__(self):
        kind = "colour" if self.colour else "grey"
        return f"<{kind} image, {self.width} wide and {self.height} high>"


def from_values(values, width, top=255):
    """An image from a flat list of pixel values, width pixels to a row."""
    values = list(values)
    if len(values) % width:
        raise ValueError(f"{len(values)} values do not make rows of {width}")
    return Image([values[i : i + width] for i in range(0, len(values), width)], top)


def read_image(path):
    """Read a PGM (grey) or PPM (colour) image file, plain-number or byte form."""
    with open(path, "rb") as handle:
        data = handle.read()
    tokens, at = [], 0
    while len(tokens) < 4:
        while at < len(data) and data[at : at + 1].isspace():
            at += 1
        if data[at : at + 1] == b"#":
            while at < len(data) and data[at : at + 1] not in (b"\n", b"\r"):
                at += 1
            continue
        start = at
        while at < len(data) and not data[at : at + 1].isspace():
            at += 1
        tokens.append(data[start:at].decode("ascii"))
    kind, width, height, top = tokens[0], int(tokens[1]), int(tokens[2]), int(tokens[3])
    if kind not in ("P2", "P3", "P5", "P6"):
        raise ValueError(f"{path!r} is not a PGM or PPM image (it starts with {kind!r})")
    channels = 3 if kind in ("P3", "P6") else 1
    count = width * height * channels
    if kind in ("P2", "P3"):
        values = [int(piece) for piece in data[at:].split() if not piece.startswith(b"#")][:count]
    else:
        at += 1  # one whitespace byte after the header
        size = 2 if top > 255 else 1
        body = data[at : at + count * size]
        values = [int.from_bytes(body[i : i + size], "big") for i in range(0, len(body), size)]
    if len(values) < count:
        raise ValueError(f"{path!r} ends before all its pixels")
    if channels == 3:
        pixels = [tuple(values[i : i + 3]) for i in range(0, count, 3)]
    else:
        pixels = values
    return from_values(pixels, width, top)


def grey(image):
    """A grey copy: each colour pixel becomes its brightness (0.299 red + 0.587 green + 0.114 blue)."""
    if not image.colour:
        return Image(image.rows, image.top)
    return Image([[0.299 * r + 0.587 * g + 0.114 * b for r, g, b in row] for row in image.rows], image.top)


def pixels(image):
    """Every pixel's brightness in one flat list, row by row."""
    plain = grey(image)
    return [value for row in plain.rows for value in row]


def shrink(image, factor):
    """A smaller image: each factor-by-factor block becomes its average."""
    plain = grey(image)
    rows = []
    for top in range(0, plain.height - factor + 1, factor):
        row = []
        for left in range(0, plain.width - factor + 1, factor):
            block = [plain.rows[top + i][left + j] for i in range(factor) for j in range(factor)]
            row.append(sum(block) / len(block))
        rows.append(row)
    return Image(rows, image.top)


def regions(image, across=3, down=3):
    """The average brightness of each region, in an across-by-down grid, as a flat list."""
    plain = grey(image)
    result = []
    for r in range(down):
        for c in range(across):
            top, bottom = r * plain.height // down, (r + 1) * plain.height // down
            left, right = c * plain.width // across, (c + 1) * plain.width // across
            block = [plain.rows[i][j] for i in range(top, bottom) for j in range(left, right)]
            result.append(sum(block) / len(block) if block else 0.0)
    return result


def colours(image):
    """The average red, green and blue of a colour image."""
    if not image.colour:
        raise ValueError("colours needs a colour image")
    count = image.width * image.height
    totals = [0, 0, 0]
    for row in image.rows:
        for pixel in row:
            for k in range(3):
                totals[k] += pixel[k]
    return {"red": totals[0] / count, "green": totals[1] / count, "blue": totals[2] / count}


def edges(image):
    """How sharply brightness changes, across and down (average difference between neighbours)."""
    plain = grey(image)
    across = [abs(row[j + 1] - row[j]) for row in plain.rows for j in range(plain.width - 1)]
    down = [abs(plain.rows[i + 1][j] - plain.rows[i][j]) for i in range(plain.height - 1) for j in range(plain.width)]
    return {
        "across": sum(across) / len(across) if across else 0.0,
        "down": sum(down) / len(down) if down else 0.0,
    }


KERNELS = {
    # small grids of weights; each new pixel is the weighted sum of the pixels under the grid
    "blur": [[1 / 9, 1 / 9, 1 / 9], [1 / 9, 1 / 9, 1 / 9], [1 / 9, 1 / 9, 1 / 9]],
    "sharpen": [[0, -1, 0], [-1, 5, -1], [0, -1, 0]],
    "outline": [[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]],
    "edges across": [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
    "edges down": [[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
    "emboss": [[-2, -1, 0], [-1, 1, 1], [0, 1, 2]],
}


def apply_kernel(image, kernel, keep_in_range=True):
    """Slide a small grid of weights (a kernel) over a picture (convolution).

    Each new pixel is the sum of (weight x pixel) over the grid centred on it.
    kernel is a grid such as [[0, -1, 0], [-1, 5, -1], [0, -1, 0]] or a name
    from ml.images.KERNELS: blur, sharpen, outline, edges across, edges down,
    emboss. The picture is made grey first. Pixels at the border reuse the
    nearest edge pixel. With keep_in_range the results are rounded and kept
    between 0 and the image's top value, so the result can be printed.
    This is the operation inside a convolutional neural network, where the
    weights are learned instead of chosen. Like those networks it does not
    flip the kernel first (strictly, cross-correlation); for a symmetric
    kernel such as blur or outline the two are the same.
    """
    if isinstance(kernel, str):
        if kernel not in KERNELS:
            raise ValueError(f"no kernel called {kernel!r}; choose from {', '.join(KERNELS)}")
        kernel = KERNELS[kernel]
    size_down, size_across = len(kernel), len(kernel[0])
    if size_down % 2 == 0 or size_across % 2 == 0:
        raise ValueError("a kernel needs an odd number of rows and columns, such as 3 by 3")
    plain = grey(image)
    half_down, half_across = size_down // 2, size_across // 2
    rows = []
    for i in range(plain.height):
        row = []
        for j in range(plain.width):
            total = 0
            for a in range(size_down):
                y = min(max(i + a - half_down, 0), plain.height - 1)
                for b in range(size_across):
                    x = min(max(j + b - half_across, 0), plain.width - 1)
                    total += kernel[a][b] * plain.rows[y][x]
            if keep_in_range:
                total = min(max(round(total), 0), plain.top)
            row.append(total)
        rows.append(row)
    return Image(rows, plain.top)


def pool(image, size=2, how="max"):
    """Summarise each size-by-size block of a picture with one number (pooling).

    how="max" keeps the strongest pixel in each block; how="average" keeps the
    block's average (the same as shrink). A small shift of the picture often
    leaves the pooled result unchanged, which is why convolutional networks
    pool after each kernel.
    """
    if how not in ("max", "average"):
        raise ValueError('how must be "max" or "average"')
    plain = grey(image)
    rows = []
    for top in range(0, plain.height - size + 1, size):
        row = []
        for left in range(0, plain.width - size + 1, size):
            block = [plain.rows[top + i][left + j] for i in range(size) for j in range(size)]
            row.append(max(block) if how == "max" else sum(block) / len(block))
        rows.append(row)
    return Image(rows, plain.top)


def shift(image, across=0, down=0, fill=0):
    """The same picture moved across (right if positive) and down, with fill in the uncovered pixels.

    Shifted copies of practice pictures are extra practice records that still
    have the right answer (dataset augmentation).
    """
    rows = []
    for i in range(image.height):
        row = []
        for j in range(image.width):
            y, x = i - down, j - across
            inside = 0 <= y < image.height and 0 <= x < image.width
            row.append(image.rows[y][x] if inside else fill)
        rows.append(row)
    return Image(rows, image.top)


SHADES = " .:-=+*#%@"


def print_image(image, width=None, top=None, show=print):
    """Draw a picture with characters, darkest as spaces and brightest as @.

    Pass an Image, or a flat list of values with width=.
    """
    if not isinstance(image, Image):
        image = from_values(image, width, top or max(image) or 1)
    plain = grey(image)
    top = top or image.top or 1
    for row in plain.rows:
        line = ""
        for value in row:
            level = min(len(SHADES) - 1, max(0, int(value / top * (len(SHADES) - 1) + 0.5)))
            line += SHADES[level] * 2
        show(line.rstrip())


def to_record(image, prefix="p", answer=None, answer_column="answer"):
    """A record with one column per pixel (p0, p1, ...), ready for ml.nearest or ml.tree."""
    record = Record({f"{prefix}{i}": value for i, value in enumerate(pixels(image))})
    if answer is not None:
        record[answer_column] = answer
    return record
