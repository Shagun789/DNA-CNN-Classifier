from Bio import Entrez, SeqIO
import os
import time

Entrez.email = "your_email@example.com"  # apna email daalo, jo pehle daala tha wahi rakho

VIRUS_QUERIES = {
    "influenza": "Influenza A virus[Organism] AND segment 4[Title] AND complete cds[Title]",
    "coronavirus": "Severe acute respiratory syndrome coronavirus 2[Organism] AND complete genome[Title]",
    "hiv": "Human immunodeficiency virus 1[Organism] AND complete genome[Title]",
    "ebola": "Zaire ebolavirus[Organism] AND complete genome[Title]",
    "rhinovirus": "Rhinovirus[Organism] AND complete genome[Title]"
}

NUM_STRAINS_PER_VIRUS = 10

os.makedirs("data/raw_sequences", exist_ok=True)

for virus_name, query in VIRUS_QUERIES.items():
    print(f"\nSearching NCBI for {virus_name}...")
    
    # Step 1: search karke IDs dhoondo
    search_handle = Entrez.esearch(db="nucleotide", term=query, retmax=NUM_STRAINS_PER_VIRUS)
    search_result = Entrez.read(search_handle)
    search_handle.close()
    
    id_list = search_result["IdList"]
    print(f"Found {len(id_list)} genomes for {virus_name}")
    
    if len(id_list) == 0:
        print(f"WARNING: No results for {virus_name}, skipping!")
        continue
    
    # Step 2: har ID ka FASTA fetch karo aur alag file mein save karo
    virus_folder = f"data/raw_sequences/{virus_name}"
    os.makedirs(virus_folder, exist_ok=True)
    
    for i, seq_id in enumerate(id_list):
        try:
            fetch_handle = Entrez.efetch(db="nucleotide", id=seq_id, rettype="fasta", retmode="text")
            record = SeqIO.read(fetch_handle, "fasta")
            fetch_handle.close()
            
            filepath = f"{virus_folder}/{virus_name}_{i+1}.fasta"
            SeqIO.write(record, filepath, "fasta")
            print(f"  Saved {filepath} (length: {len(record.seq)})")
            
            time.sleep(0.4)  # NCBI ko itna rate-limit chahiye, warna block ho jaate hain
        except Exception as e:
            print(f"  Failed to fetch {seq_id}: {e}")

print("\nDone! Check data/raw_sequences/ folders.")