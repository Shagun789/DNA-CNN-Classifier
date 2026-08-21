import numpy as np
from Bio import SeqIO
import os
import matplotlib.pyplot as plt

def chaos_game_representation(sequence, resolution=64):
    """
    Converts a DNA sequence into a 2D image (numpy array) using
    Chaos Game Representation. Each nucleotide moves the point
    halfway toward its assigned corner.
    """
    corners = {
        'A': (0, 0),
        'T': (0, 1),
        'G': (1, 0),
        'C': (1, 1)
    }

    x, y = 0.5, 0.5
    grid = np.zeros((resolution, resolution))

    for base in sequence.upper():
        if base not in corners:
            continue  # skip N or other ambiguous bases
        cx, cy = corners[base]
        x = (x + cx) / 2
        y = (y + cy) / 2

        # Map (x,y) in [0,1] range to grid pixel coordinates
        px = min(int(x * resolution), resolution - 1)
        py = min(int(y * resolution), resolution - 1)
        grid[py, px] += 1

    # Normalize (log scale helps visualize density better)
    grid = np.log1p(grid)
    if grid.max() > 0:
        grid = grid / grid.max()

    return grid


def chunk_sequence(sequence, chunk_size=1000, overlap=200):
    """Splits a long genome into overlapping chunks (more training samples)."""
    chunks = []
    step = chunk_size - overlap
    for start in range(0, len(sequence) - chunk_size + 1, step):
        chunks.append(sequence[start:start + chunk_size])
    return chunks


if __name__ == "__main__":
    # Quick test: generate CGR for one virus and visualize it
    test_file = "data/raw_sequences/coronavirus.fasta"
    record = SeqIO.read(test_file, "fasta")
    sequence = str(record.seq)

    print(f"Sequence length: {len(sequence)}")

    chunks = chunk_sequence(sequence, chunk_size=1000, overlap=200)
    print(f"Number of chunks from this genome: {len(chunks)}")

    # Generate and show CGR image for the first chunk
    image = chaos_game_representation(chunks[0], resolution=64)

    plt.imshow(image, cmap='gray')
    plt.title("Chaos Game Representation - Coronavirus (chunk 1)")
    plt.savefig("test_cgr_output.png")
    print("Saved test_cgr_output.png - open it to see the result!")