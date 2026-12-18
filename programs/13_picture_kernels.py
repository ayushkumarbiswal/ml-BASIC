# Lesson 13 (stage 2): pictures through a small window.
# A kernel is a small grid of weights slid over a picture. Each new pixel is a weighted sum
# of its neighbours. Blur, sharpen and edge-finding are just different weights.
import mlbasic as ml

digits = ml.data.example("digits")
seven = next(row for row in digits if row["digit"] == 7)
picture = ml.images.from_values([seven[f"p{i}"] for i in range(64)], width=8, top=16)

print("The digit 7, 8 by 8 pixels:")
ml.images.print_image(picture)

# By hand: the weighted sum for one pixel, row 2 column 3, with the edges-across kernel
kernel = ml.images.KERNELS["edges across"]
total = 0
for a in range(3):
    for b in range(3):
        total += kernel[a][b] * picture.rows[2 + a - 1][3 + b - 1]
print()
print("Edges across, at row 2 column 3, by hand:", total)
print(
    "The same pixel from the library:        ", ml.images.apply_kernel(picture, kernel, keep_in_range=False).rows[2][3]
)

for name in ["blur", "edges across", "edges down", "outline"]:
    print()
    print(name)
    ml.images.print_image(ml.images.apply_kernel(picture, name))

# A kernel of your own: brighten pixels that have a bright pixel to their left
mine = [[0, 0, 0], [1, 1, 0], [0, 0, 0]]
print()
print("my kernel")
ml.images.print_image(ml.images.apply_kernel(picture, mine))

# POOLING: keep the strongest pixel in each 2 by 2 block. A convolutional network
# slides kernels, then pools, then slides more kernels over the smaller picture.
outline = ml.images.apply_kernel(picture, "outline")
print()
print("outline, then max-pooled 2 by 2 (4 by 4 pixels)")
ml.images.print_image(ml.images.pool(outline, 2))

# TRY
# 1. Predict first: what does [[0, 0, 0], [0, 1, 0], [0, 0, 0]] do to a picture? Run it.
# 2. In a convolutional neural network the kernel weights are learned, not chosen (stage 5).
#    Which of the kernels above would help tell a 1 from a 7?
