import numpy as np
import os
import json
import random
from Bio import SeqIO
from cgr_generator import chaos_game_representation, chunk_sequence

RAW_DATA_DIR = "data/raw_sequences"
VIRUS_NAMES = ["influenza", "coronavirus", "hiv", "ebola", "rhinovirus"]

label_map = {name: idx for idx, name in enumerate(VIRUS_NAMES)}
print("Label mapping:", label_map)

# Step 1: har virus ke saare chunks collect karo (images abhi nahi banayenge, pehle count dekhenge)
all_chunks = {name: [] for name in VIRUS_NAMES}

for virus_name in VIRUS_NAMES:
    virus_folder = os.path.join(RAW_DATA_DIR, virus_name)
    fasta_files = [f for f in os.listdir(virus_folder) if f.endswith(".fasta")]
    
    for fasta_file in fasta_files:
        filepath = os.path.join(virus_folder, fasta_file)
        record = SeqIO.read(filepath, "fasta")
        sequence = str(record.seq)
        
        # chunk_size aur overlap chota kiya taaki chote genomes se bhi zyada chunks banein
        chunks = chunk_sequence(sequence, chunk_size=500, overlap=350)
        all_chunks[virus_name].extend(chunks)
    
    print(f"{virus_name}: {len(all_chunks[virus_name])} raw chunks available")

# Step 2: sabse chota class dhoondo, sabko usi count tak balance karo
min_count = min(len(chunks) for chunks in all_chunks.values())
print(f"\nBalancing all classes to {min_count} chunks each")

random.seed(42)
X_data = []
y_data = []

for virus_name in VIRUS_NAMES:
    chunks = all_chunks[virus_name]
    balanced_chunks = random.sample(chunks, min_count)  # random subset, sabme equal
    
    for chunk in balanced_chunks:
        cgr_image = chaos_game_representation(chunk, resolution=64)
        X_data.append(cgr_image)
        y_data.append(label_map[virus_name])

X_data = np.array(X_data)
y_data = np.array(y_data)

print(f"\nFinal balanced dataset shape: X={X_data.shape}, y={y_data.shape}")

os.makedirs("data", exist_ok=True)
np.save("data/X_data.npy", X_data)
np.save("data/y_data.npy", y_data)

with open("data/label_map.json", "w") as f:
    json.dump(label_map, f, indent=2)

print("Saved X_data.npy, y_data.npy, and label_map.json to data/")